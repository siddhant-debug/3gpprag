from __future__ import annotations

import tiktoken

import config

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Canonical tiktoken-based token counter. Import from here — do not reimplement."""
    return len(_enc.encode(text))


def assemble_context(
    chroma_chunks: list[dict],
    structured_text: str | None,
    max_tokens: int = config.MAX_CONTEXT_TOKENS,
) -> tuple[str, list[dict]]:
    """Fill context up to max_tokens. Semantic chunks first, structured text second.

    Chunks that carry graph_distance=0 (seeds) are packed before graph_distance=1
    neighbours. Neighbour chunks are prefixed with a provenance label:
        [Referenced via {graph_rel} from {source_clause}]

    Format per chunk:
        [{spec_id} — {clause_id} — {clause_title}]
        {text}
        ---

    Structured text appended after "=== Structured Data ===" separator if budget allows.
    A single oversized chunk is truncated rather than skipped.

    Returns:
        context_string:  assembled text to pass to build_prompt()
        included_chunks: subset of chroma_chunks actually included (for citation)
    """
    # Sort: distance=0 seeds first, then distance=1 neighbours (preserving original order
    # within each group so RRF ranking is respected).
    seeds     = [c for c in chroma_chunks if c.get("graph_distance", 0) == 0]
    neighbors = [c for c in chroma_chunks if c.get("graph_distance", 0) > 0]
    ordered   = seeds + neighbors

    parts: list[str] = []
    included: list[dict] = []
    used = 0

    for chunk in ordered:
        distance = chunk.get("graph_distance", 0)
        rel      = chunk.get("graph_rel", "")
        source   = chunk.get("graph_source", "")

        header = f"[{chunk['spec_id']} — {chunk['clause_id']} — {chunk['clause_title']}]"
        if distance > 0 and rel and rel not in ("seed", "graph_seed"):
            provenance = f"[Referenced via {rel}"
            if source:
                provenance += f" from {source}"
            provenance += "]"
            header = f"{provenance}\n{header}"

        block = f"{header}\n{chunk['text']}\n---"
        block_tokens = count_tokens(block)

        if used + block_tokens <= max_tokens:
            parts.append(block)
            included.append(chunk)
            used += block_tokens
        elif used < max_tokens:
            # First overflow: truncate to fit remaining budget
            remaining = max_tokens - used
            token_ids = _enc.encode(block)
            truncated = _enc.decode(token_ids[:remaining])
            parts.append(truncated)
            included.append(chunk)
            used = max_tokens
            break
        else:
            break

    if structured_text and used < max_tokens:
        combined = f"\n=== Structured Data ===\n{structured_text}"
        combined_tokens = count_tokens(combined)
        remaining = max_tokens - used
        if combined_tokens <= remaining:
            parts.append(combined)
            used += combined_tokens
        else:
            token_ids = _enc.encode(combined)
            truncated = _enc.decode(token_ids[:remaining])
            parts.append(truncated)

    return "\n\n".join(parts), included


def build_prompt(context: str, question: str) -> str:
    return (
        f"{config.SYSTEM_PROMPT.format(context=context)}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
