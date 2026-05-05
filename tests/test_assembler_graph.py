"""Tests for generation/assembler.py — graph-distance-aware context assembly."""
import pytest

from generation.assembler import assemble_context, count_tokens


def _chunk(spec_id, clause_id, text, distance=0, rel="seed", source=""):
    return {
        "chunk_id":      f"{spec_id}_{clause_id}_0",
        "text":          text,
        "score":         0.9,
        "spec_id":       spec_id,
        "release":       "Rel-19",
        "clause_id":     clause_id,
        "clause_title":  f"Clause {clause_id}",
        "page":          -1,
        "graph_distance": distance,
        "graph_rel":     rel,
        "graph_source":  source,
    }


# ── Ordering: seeds before neighbours ────────────────────────────────────────

def test_seeds_appear_before_neighbors():
    seed     = _chunk("29.503", "4.2.1", "Seed text", distance=0)
    neighbor = _chunk("29.503", "4.2",   "Neighbor text", distance=1, rel="HAS_PARENT",
                      source="clause:29.503:4.2.1")
    # Pass neighbor first — assembler must reorder
    ctx, included = assemble_context([neighbor, seed], None)
    seed_pos     = ctx.index("Seed text")
    neighbor_pos = ctx.index("Neighbor text")
    assert seed_pos < neighbor_pos, "Seed chunk must appear before neighbour"


def test_both_chunks_included_within_budget():
    seed     = _chunk("29.503", "4.2.1", "Short seed.", distance=0)
    neighbor = _chunk("29.503", "4.2",   "Short neighbor.", distance=1, rel="HAS_PARENT")
    ctx, included = assemble_context([seed, neighbor], None)
    assert len(included) == 2


# ── Provenance labels ─────────────────────────────────────────────────────────

def test_neighbor_has_provenance_label():
    seed     = _chunk("29.503", "4.2.1", "Seed text", distance=0)
    neighbor = _chunk("29.502", "5",     "Cited text", distance=1, rel="CITES",
                      source="clause:29.503:4.2.1")
    ctx, _ = assemble_context([seed, neighbor], None)
    assert "Referenced via CITES" in ctx


def test_neighbor_provenance_includes_source():
    seed     = _chunk("29.503", "4.2.1", "Seed", distance=0)
    neighbor = _chunk("29.502", "5",     "Cited", distance=1, rel="CITES",
                      source="clause:29.503:4.2.1")
    ctx, _ = assemble_context([seed, neighbor], None)
    assert "clause:29.503:4.2.1" in ctx


def test_seed_has_no_provenance_label():
    seed = _chunk("29.503", "4.2.1", "Seed text", distance=0)
    ctx, _ = assemble_context([seed], None)
    assert "Referenced via" not in ctx


def test_graph_seed_rel_has_no_provenance_label():
    chunk = _chunk("29.503", "4.2.1", "Seed text", distance=0, rel="graph_seed")
    ctx, _ = assemble_context([chunk], None)
    assert "Referenced via" not in ctx


# ── Token budget ──────────────────────────────────────────────────────────────

def test_token_budget_respected():
    long_text = "word " * 500
    chunks = [_chunk("29.503", str(i), long_text) for i in range(10)]
    ctx, included = assemble_context(chunks, None, max_tokens=500)
    assert count_tokens(ctx) <= 500


def test_single_oversized_chunk_truncated():
    long_text = "token " * 5000
    chunk = _chunk("29.503", "4", long_text)
    ctx, included = assemble_context([chunk], None, max_tokens=100)
    assert count_tokens(ctx) <= 100
    assert len(included) == 1


# ── Structured text appended after chunks ────────────────────────────────────

def test_structured_text_appended():
    seed = _chunk("29.503", "4", "Spec text")
    ctx, _ = assemble_context([seed], "Endpoint: PUT /ue-contexts")
    assert "Structured Data" in ctx
    assert "Endpoint: PUT /ue-contexts" in ctx


def test_structured_text_not_appended_when_budget_full():
    long_text = "token " * 400
    chunks = [_chunk("29.503", str(i), long_text) for i in range(5)]
    ctx, _ = assemble_context(chunks, "Structured data here", max_tokens=500)
    # Budget may be exhausted; structured data should not overflow
    assert count_tokens(ctx) <= 500


# ── Backward compatibility: chunks without graph_distance ────────────────────

def test_plain_chunks_without_graph_distance_work():
    plain_chunk = {
        "chunk_id": "29.503_4_0", "text": "Plain text", "score": 0.9,
        "spec_id": "29.503", "release": "Rel-19", "clause_id": "4",
        "clause_title": "General", "page": -1,
    }
    ctx, included = assemble_context([plain_chunk], None)
    assert "Plain text" in ctx
    assert len(included) == 1
