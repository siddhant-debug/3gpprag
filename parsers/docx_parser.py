"""3GPP DOCX parser.

CRITICAL: iterates doc.element.body — NOT doc.paragraphs.
doc.paragraphs silently skips all <w:tbl> elements, causing tables to be lost.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Iterator

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from parsers.chunker import Clause

logger = logging.getLogger(__name__)

# ── Regexes ───────────────────────────────────────────────────────────────────

_HEADING_RE   = re.compile(r'^Heading\s+\d+$', re.IGNORECASE)
_CLAUSE_ID_RE = re.compile(r'^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\s+(.*)', re.DOTALL)
# Forward pattern: "TS 29.502 [2], clause 5.2.1" or "TS 29.502, clause 5.2.1"
# [\s,\[\]0-9]* handles reference markers like [2] or [3GPP TS...]
_XREF_RE      = re.compile(
    r'(?:TS|TR)\s*(\d{2,3}\.\d{3})'
    r'(?:[\s,\[\]0-9]*?(?:clause|section|subclause)[\s,]*([\d.]+))?',
    re.IGNORECASE,
)
# Reverse pattern: "clause 5.2.1 of TS 29.502" / "subclause 5.2.1 in TS 29.502"
_XREF_REV_RE  = re.compile(
    r'(?:clause|section|subclause)\s+([\d.]+)\s+(?:of|in)\s+(?:TS|TR)\s*(\d{2,3}\.\d{3})',
    re.IGNORECASE,
)
_SPEC_NORM_RE = re.compile(r'(?:TS|TR)?(\d{5})', re.IGNORECASE)

_SKIP_TITLES = frozenset({
    "references", "foreword", "scope", "change history",
    "intellectual property", "modal verbs", "release",
    "abbreviations", "definitions",
})
MIN_CLAUSE_CHARS = 80


# ── Public API ────────────────────────────────────────────────────────────────

def parse_docx(
    path: str | Path,
    spec_id: str,
    release: str,
    version: str = "",
) -> list[Clause]:
    path = Path(path)
    spec_id = _normalize_spec_id(spec_id)
    logger.info("parse_docx: %s  spec_id=%r release=%r", path.name, spec_id, release)

    doc = Document(str(path))
    clauses: list[Clause] = []

    current_id:    str | None  = None
    current_title: str | None  = None
    current_lines: list[str]   = []
    current_page:  int         = 0
    para_idx:      int         = 0

    def flush(end_para: int) -> None:
        if current_id is None:
            return
        if current_title and current_title.lower() in _SKIP_TITLES:
            return
        text = "\n".join(
            " ".join(ln.replace("\xa0", " ").split())
            for ln in current_lines
            if ln.strip()
        ).strip()
        if len(text) < MIN_CLAUSE_CHARS:
            return
        clauses.append(Clause(
            spec_id=spec_id,
            release=release,
            clause_id=current_id,
            clause_title=current_title or "",
            text=text,
            page=current_page,
            parent_id=_infer_parent(current_id),
            cross_refs=_extract_cross_refs(text, current_id, spec_id),
        ))

    for kind, element in _iter_body_elements(doc):
        if kind == "para":
            para: Paragraph = element
            raw = para.text.strip()
            if not raw:
                para_idx += 1
                continue
            if _is_heading(para):
                flush(para_idx)
                parsed = _parse_heading(raw)
                if parsed:
                    current_id, current_title = parsed
                    current_lines = []
                    current_page  = para_idx
                else:
                    current_id    = None
                    current_title = raw
                    current_lines = []
                    current_page  = para_idx
            else:
                if current_id is not None:
                    current_lines.append(raw)
            para_idx += 1

        elif kind == "table":
            table: Table = element
            if current_id is not None:
                table_text = _extract_table_text(table)
                if table_text:
                    current_lines.append(table_text)

    flush(para_idx)
    logger.info("parse_docx: extracted %d clauses from %s", len(clauses), path.name)
    return clauses


# ── Body element iterator ─────────────────────────────────────────────────────

def _iter_body_elements(doc: Document) -> Iterator[tuple[str, Any]]:
    """Yield ('para', Paragraph) or ('table', Table) in document order.

    This is the only correct approach — doc.paragraphs skips <w:tbl> elements.
    """
    for child in doc.element.body:
        tag = child.tag
        if tag == qn("w:p"):
            yield "para", Paragraph(child, doc)
        elif tag == qn("w:tbl"):
            yield "table", Table(child, doc)


# ── Table extraction ──────────────────────────────────────────────────────────

def _extract_table_text(table: Table) -> str:
    """Convert a DOCX table into structured 'Header: Value | Header: Value' rows.

    Strategy:
    - Row 0 = headers (skip if it's a single merged spanning cell — acts as a title).
    - Subsequent rows: emit "header1: cell1 | header2: cell2 | ..."
    - Skip rows where all cells are empty after stripping (handles w:vMerge).
    3GPP IE tables have columns: IE/Group Name | Presence | Range | IE type | Semantics.
    """
    rows = table.rows
    if not rows:
        return ""

    def _cell_text(cell) -> str:
        return cell.text.replace("\xa0", " ").strip()

    def _row_texts(row) -> list[str]:
        return [_cell_text(c) for c in row.cells]

    # Row 0: check if it's a spanning title (all cells have same text → merged)
    first_row = _row_texts(rows[0])
    non_empty = [t for t in first_row if t]
    if not non_empty:
        return ""

    # Detect single-cell spanning row (table title, not headers)
    unique_texts = set(non_empty)
    if len(unique_texts) == 1 and len(first_row) > 1:
        # Row 0 is a merged title; row 1 (if exists) may be the real header
        if len(rows) < 2:
            return non_empty[0]
        headers = _row_texts(rows[1])
        data_rows = rows[2:]
    else:
        headers = first_row
        data_rows = rows[1:]

    # Filter blank headers
    header_clean = [h if h else f"Col{i}" for i, h in enumerate(headers)]

    lines: list[str] = []
    for row in data_rows:
        cells = _row_texts(row)
        # Skip entirely empty rows (w:vMerge artifacts)
        if not any(cells):
            continue
        # Pad or trim cells to match headers
        padded = cells + [""] * max(0, len(header_clean) - len(cells))
        pairs = [
            f"{h}: {v}"
            for h, v in zip(header_clean, padded)
            if v  # omit empty value pairs to keep output clean
        ]
        if pairs:
            lines.append(" | ".join(pairs))

    return "\n".join(lines)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalize_spec_id(raw: str) -> str:
    """Normalize to '29.503' format.
    Accepts: 'TS29503', '29503', '29.503', 'ts29503_nudm_uecm.yaml'.
    """
    m = _SPEC_NORM_RE.search(raw)
    if m:
        digits = m.group(1)
        return f"{digits[:2]}.{digits[2:]}"
    cleaned = raw.upper().lstrip("TS").replace(".", "")
    if len(cleaned) >= 5:
        return f"{cleaned[:2]}.{cleaned[2:]}"
    return raw


def _is_heading(para: Paragraph) -> bool:
    return bool(_HEADING_RE.match(para.style.name))


def _parse_heading(text: str) -> tuple[str, str] | None:
    m = _CLAUSE_ID_RE.match(text.strip())
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def _infer_parent(clause_id: str) -> str | None:
    parts = clause_id.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else None


def _extract_cross_refs(text: str, source_clause: str, source_spec: str) -> list[dict]:
    """Return list of {source_spec, source_clause, target_spec, target_clause, raw_text}.

    Two pass extraction:
      Pass 1 (forward):  "TS 29.502 [2], clause 5.2.1" → spec then optional clause
      Pass 2 (reverse):  "clause 5.2.1 of TS 29.502"  → clause then spec
    Deduplicates by (target_spec, target_clause) so the same reference is not
    stored twice when both patterns fire on the same span of text.
    """
    seen: set[tuple[str, str | None]] = set()
    refs: list[dict] = []

    def _add(target_spec: str, target_clause: str | None, raw: str) -> None:
        target_spec = target_spec.replace(" ", "")
        # Strip trailing punctuation from clause IDs captured before end-of-sentence
        if target_clause:
            target_clause = target_clause.rstrip(".,;)")
        key = (target_spec, target_clause)
        if key in seen:
            return
        seen.add(key)
        refs.append({
            "source_spec":   source_spec,
            "source_clause": source_clause,
            "target_spec":   target_spec,
            "target_clause": target_clause,
            "raw_text":      raw,
        })

    # Pass 1: forward pattern
    for m in _XREF_RE.finditer(text):
        target_spec   = m.group(1)
        target_clause = m.group(2) if m.lastindex and m.lastindex >= 2 else None
        _add(target_spec, target_clause, m.group(0))

    # Pass 2: reverse pattern ("clause X of TS YY.ZZZ")
    for m in _XREF_REV_RE.finditer(text):
        target_clause = m.group(1)
        target_spec   = m.group(2)
        _add(target_spec, target_clause, m.group(0))

    return refs
