"""Tests for graph/graph_builder.py — incremental graph population."""
import networkx as nx
import pytest
from dataclasses import dataclass, field
from typing import Optional

from graph.graph_builder import add_clause_graph, add_citation_graph, add_entity_graph


# ── Minimal stubs matching parser dataclasses ─────────────────────────────────

@dataclass
class _Clause:
    spec_id:      str
    release:      str
    clause_id:    str
    clause_title: str
    text:         str = ""
    page:         Optional[int] = None
    parent_id:    Optional[str] = None
    cross_refs:   list = field(default_factory=list)


@dataclass
class _AttributeRow:
    field_name:   str
    is_mandatory: bool
    field_type:   Optional[str] = None
    ref_spec:     Optional[str] = None
    ref_type:     Optional[str] = None
    description:  Optional[str] = None


@dataclass
class _DataTypeRow:
    type_name:   str
    spec_id:     str
    release:     str
    description: Optional[str] = None
    clause_ref:  Optional[str] = None
    attributes:  list = field(default_factory=list)


@dataclass
class _EndpointRow:
    path:         str
    method:       str
    operation_id: Optional[str] = None
    summary:      Optional[str] = None
    clause_ref:   Optional[str] = None


@dataclass
class _ParsedYaml:
    api_name:   str
    spec_id:    str
    release:    str
    version:    Optional[str] = None
    base_path:  Optional[str] = None
    data_types: list = field(default_factory=list)
    endpoints:  list = field(default_factory=list)


# ── add_clause_graph ──────────────────────────────────────────────────────────

def test_add_clause_graph_creates_spec_node():
    G = nx.MultiDiGraph()
    clauses = [_Clause(spec_id="29.503", release="Rel-19", clause_id="4", clause_title="General")]
    add_clause_graph(G, "29.503", "Rel-19", clauses)
    assert G.has_node("spec:29.503")


def test_add_clause_graph_creates_clause_nodes():
    G = nx.MultiDiGraph()
    clauses = [
        _Clause("29.503", "Rel-19", "4",     "General"),
        _Clause("29.503", "Rel-19", "4.2",   "UE Context", parent_id="4"),
        _Clause("29.503", "Rel-19", "4.2.1", "Registration", parent_id="4.2"),
    ]
    added = add_clause_graph(G, "29.503", "Rel-19", clauses)
    assert added == 3
    assert G.has_node("clause:29.503:4.2.1")


def test_add_clause_graph_has_parent_edge_from_parent_id():
    G = nx.MultiDiGraph()
    clauses = [_Clause("29.503", "Rel-19", "4.2.1", "Reg", parent_id="4.2")]
    add_clause_graph(G, "29.503", "Rel-19", clauses)
    rels = [d["rel"] for _, _, d in G.edges("clause:29.503:4.2.1", data=True)]
    assert "HAS_PARENT" in rels


def test_add_clause_graph_has_parent_edge_inferred():
    G = nx.MultiDiGraph()
    # parent_id=None → infer from clause_id
    clauses = [_Clause("29.503", "Rel-19", "4.2.1", "Reg", parent_id=None)]
    add_clause_graph(G, "29.503", "Rel-19", clauses)
    rels = [d["rel"] for _, _, d in G.edges("clause:29.503:4.2.1", data=True)]
    assert "HAS_PARENT" in rels


def test_add_clause_graph_idempotent():
    G = nx.MultiDiGraph()
    clauses = [_Clause("29.503", "Rel-19", "4", "General")]
    add_clause_graph(G, "29.503", "Rel-19", clauses)
    count_before = G.number_of_nodes()
    added = add_clause_graph(G, "29.503", "Rel-19", clauses)
    assert added == 0  # no new nodes added
    assert G.number_of_nodes() == count_before


# ── add_citation_graph ────────────────────────────────────────────────────────

def test_add_citation_graph_creates_cites_edges():
    G = nx.MultiDiGraph()
    cross_refs = [
        {"source_spec": "29.503", "source_clause": "4.2.1",
         "target_spec": "29.502", "target_clause": "5", "raw_text": "TS 29.502 clause 5"},
    ]
    added = add_citation_graph(G, cross_refs)
    assert added == 1
    cites = [(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "CITES"]
    assert ("clause:29.503:4.2.1", "clause:29.502:5") in cites


def test_add_citation_graph_creates_stub_nodes():
    G = nx.MultiDiGraph()
    cross_refs = [
        {"source_spec": "29.503", "source_clause": "4.2.1",
         "target_spec": "29.502", "target_clause": "5", "raw_text": ""},
    ]
    add_citation_graph(G, cross_refs)
    assert G.has_node("clause:29.503:4.2.1")
    assert G.has_node("clause:29.502:5")


def test_add_citation_graph_skips_missing_specs():
    G = nx.MultiDiGraph()
    bad_refs = [{"source_spec": "", "target_spec": "29.502", "source_clause": "", "target_clause": ""}]
    added = add_citation_graph(G, bad_refs)
    assert added == 0


def test_add_citation_graph_spec_level_ref():
    G = nx.MultiDiGraph()
    # No source_clause → spec-level node
    cross_refs = [
        {"source_spec": "29.503", "source_clause": "",
         "target_spec": "29.502", "target_clause": "5", "raw_text": "TS 29.502"},
    ]
    add_citation_graph(G, cross_refs)
    assert G.has_node("spec:29.503")


# ── add_entity_graph ──────────────────────────────────────────────────────────

def test_add_entity_graph_adds_api_node():
    G = nx.MultiDiGraph()
    parsed = _ParsedYaml(api_name="Nudm_UECM", spec_id="29.503", release="Rel-19",
                         version="1.0", base_path="/nudm-uecm/v1")
    counts = add_entity_graph(G, parsed, "29.503", "Rel-19")
    assert G.has_node("api:29.503:Nudm_UECM")
    assert counts["apis"] == 1


def test_add_entity_graph_adds_data_types():
    G = nx.MultiDiGraph()
    dt = _DataTypeRow(type_name="UeContextId", spec_id="29.503", release="Rel-19")
    parsed = _ParsedYaml(api_name="Nudm_UECM", spec_id="29.503", release="Rel-19",
                         data_types=[dt])
    counts = add_entity_graph(G, parsed, "29.503", "Rel-19")
    assert G.has_node("dtype:29.503:UeContextId")
    assert counts["data_types"] == 1


def test_add_entity_graph_adds_endpoints():
    G = nx.MultiDiGraph()
    ep = _EndpointRow(path="/ue-contexts/{ueId}", method="PUT",
                      operation_id="RegisterUeContext", summary="Register UE context")
    parsed = _ParsedYaml(api_name="Nudm_UECM", spec_id="29.503", release="Rel-19",
                         endpoints=[ep])
    counts = add_entity_graph(G, parsed, "29.503", "Rel-19")
    assert G.has_node("endpoint:29.503:RegisterUeContext")
    assert counts["endpoints"] == 1


def test_add_entity_graph_described_in_edge_when_clause_exists():
    G = nx.MultiDiGraph()
    # Pre-add the clause node that the endpoint references
    G.add_node("clause:29.503:4.2.1", type="clause", spec_id="29.503",
               clause_id="4.2.1", clause_title="Reg", release="Rel-19")
    ep = _EndpointRow(path="/ue-contexts/{ueId}", method="PUT",
                      operation_id="Reg", clause_ref="4.2.1")
    parsed = _ParsedYaml(api_name="Nudm_UECM", spec_id="29.503",
                         release="Rel-19", endpoints=[ep])
    add_entity_graph(G, parsed, "29.503", "Rel-19")
    rels = [d["rel"] for _, _, d in G.edges("endpoint:29.503:Reg", data=True)]
    assert "DESCRIBED_IN" in rels


def test_add_clause_graph_sibling_edges():
    G = nx.MultiDiGraph()
    clauses = [
        _Clause("29.503", "Rel-19", "4.2.1", "Reg",   parent_id="4.2"),
        _Clause("29.503", "Rel-19", "4.2.2", "Dereg", parent_id="4.2"),
    ]
    add_clause_graph(G, "29.503", "Rel-19", clauses)
    sib_edges = {(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "HAS_SIBLING"}
    assert ("clause:29.503:4.2.1", "clause:29.503:4.2.2") in sib_edges
    assert ("clause:29.503:4.2.2", "clause:29.503:4.2.1") in sib_edges


def test_add_entity_graph_cross_spec_attribute_edge():
    G = nx.MultiDiGraph()
    attr = _AttributeRow(field_name="supi", is_mandatory=True,
                         ref_spec="29.571", ref_type="Supi")
    dt = _DataTypeRow(type_name="UeContextId", spec_id="29.503",
                      release="Rel-19", attributes=[attr])
    parsed = _ParsedYaml(api_name="Nudm_UECM", spec_id="29.503",
                         release="Rel-19", data_types=[dt])
    add_entity_graph(G, parsed, "29.503", "Rel-19")
    assert G.has_node("dtype:29.571:Supi")
    attr_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("rel") == "HAS_ATTRIBUTE"]
    assert ("dtype:29.503:UeContextId", "dtype:29.571:Supi") in attr_edges
