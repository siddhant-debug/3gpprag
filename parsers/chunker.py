"""Sentence-aware chunker with tiktoken token counting.

Uses cl100k_base encoding (same as GPT-4/nomic) for accurate token counts.
Word-split underestimates by 30-40% on 3GPP text due to hyphenated identifiers
like UE-NGAP-ID and dotted clause references like 4.2.2.1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import tiktoken

import config

_enc = tiktoken.get_encoding("cl100k_base")

_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')
_PARA_SPLIT_RE     = re.compile(r'\n{2,}')


@dataclass
class Clause:
    spec_id:      str
    release:      str
    clause_id:    str
    clause_title: str
    text:         str
    page:         int | None        = None
    parent_id:    str | None        = None
    cross_refs:   list[dict]        = field(default_factory=list)


@dataclass
class Chunk:
    spec_id:      str
    release:      str
    clause_id:    str
    clause_title: str
    chunk_index:  int
    text:         str
    page:         int | None  = None
    parent_id:    str | None  = None


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def chunk_clauses(clauses: list[Clause]) -> list[Chunk]:
    result: list[Chunk] = []
    for clause in clauses:
        result.extend(_chunk_clause(clause))
    return result


def _chunk_clause(clause: Clause) -> list[Chunk]:
    text = _normalize_text(clause.text)
    if count_tokens(text) <= config.MAX_CHUNK_TOKENS:
        return [_make_chunk(clause, 0, text)]

    sentences  = _get_sentences(text)
    chunks:    list[Chunk] = []
    buf:       list[str]   = []
    buf_toks:  int         = 0
    overlap:   str         = ""
    overlap_toks: int      = 0
    idx:       int         = 0

    for sent in sentences:
        sent_toks = count_tokens(sent)

        # Sentence alone exceeds limit — hard-split it
        if sent_toks >= config.MAX_CHUNK_TOKENS:
            if buf:
                chunk_text = _build_text(overlap, buf)
                chunks.append(_make_chunk(clause, idx, chunk_text))
                idx += 1
                overlap = _overlap_text(chunk_text)
                overlap_toks = count_tokens(overlap)
                buf, buf_toks = [], 0
            for sub in _hard_split(sent):
                chunks.append(_make_chunk(clause, idx, sub))
                idx += 1
                overlap = _overlap_text(sub)
                overlap_toks = count_tokens(overlap)
            continue

        # Flush when adding the sentence would exceed the budget (including overlap)
        if overlap_toks + buf_toks + sent_toks >= config.MAX_CHUNK_TOKENS and buf:
            chunk_text = _build_text(overlap, buf)
            chunks.append(_make_chunk(clause, idx, chunk_text))
            idx += 1
            overlap = _overlap_text(chunk_text)
            overlap_toks = count_tokens(overlap)
            buf, buf_toks = [sent], sent_toks
        else:
            buf.append(sent)
            buf_toks += sent_toks

    if buf:
        chunks.append(_make_chunk(clause, idx, _build_text(overlap, buf)))

    return chunks


def _normalize_text(text: str) -> str:
    lines = text.splitlines()
    normalized = []
    for line in lines:
        if line.strip():
            normalized.append(" ".join(line.replace("\xa0", " ").split()))
        else:
            normalized.append("")
    return "\n".join(normalized).strip()


def _get_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT_RE.split(text):
        para = para.strip()
        if not para:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent = sent.strip()
            if sent:
                sentences.append(sent)
    return sentences or [text.strip()]


def _overlap_text(text: str) -> str:
    """Return the last CHUNK_OVERLAP tokens of text, snapped to a sentence boundary."""
    tokens = _enc.encode(text)
    if len(tokens) <= config.CHUNK_OVERLAP:
        return text
    window_tokens = tokens[-config.CHUNK_OVERLAP:]
    window = _enc.decode(window_tokens)
    # Snap to first sentence boundary inside the window
    m = _SENTENCE_SPLIT_RE.search(window)
    if m and m.end() < len(window) - 10:
        return window[m.end():].strip()
    nl = window.find('\n')
    if 0 < nl < len(window) - 5:
        return window[nl + 1:].strip()
    return window.strip()


def _hard_split(text: str) -> list[str]:
    """Split a single oversized sentence into MAX_CHUNK_TOKENS pieces."""
    tokens = _enc.encode(text)
    parts = []
    for i in range(0, len(tokens), config.MAX_CHUNK_TOKENS):
        parts.append(_enc.decode(tokens[i: i + config.MAX_CHUNK_TOKENS]))
    return parts


def _build_text(overlap: str, sentences: list[str]) -> str:
    body = " ".join(sentences)
    return (overlap + "\n" + body).strip() if overlap else body


def _make_chunk(clause: Clause, index: int, text: str) -> Chunk:
    return Chunk(
        spec_id=clause.spec_id,
        release=clause.release,
        clause_id=clause.clause_id,
        clause_title=clause.clause_title,
        page=clause.page,
        chunk_index=index,
        text=text,
        parent_id=clause.parent_id,
    )
