"""Rule-based query classifier and entity extractor.

Zero LLM calls. O(n) string scan.

QueryRoute.POSTGRES  → question about specific API schema (endpoints, fields)
QueryRoute.CHROMA    → semantic question about spec text (how, why, explain)
QueryRoute.BOTH      → question involving both API identity and spec content
"""
from __future__ import annotations

import re
from enum import Enum


class QueryRoute(str, Enum):
    CHROMA   = "chroma"
    POSTGRES = "postgres"
    BOTH     = "both"


# ── Keyword sets ──────────────────────────────────────────────────────────────

# POSTGRES: explicit schema/API questions
_POSTGRES_KEYWORDS = frozenset({
    "endpoint", "endpoints", "path", "paths",
    "method", "methods", "get", "post", "put", "delete", "patch",
    "http", "rest", "api", "url", "uri", "route",
    "mandatory", "required field", "required fields",
    "attribute", "attributes", "field", "fields",
    "data type", "data types", "datatype", "datatypes",
    "schema", "schemas", "property", "properties",
    "ie type", "information element",
})

_POSTGRES_PHRASES = (
    "list all", "show all", "show me", "give me", "enumerate",
    "how many", "what are all", "what are the", "print all",
    "list the", "what fields", "which fields", "what endpoints",
    "which endpoints",
)

# BOTH: procedure/service questions that need schema + spec context
_BOTH_KEYWORDS = frozenset({
    "procedure", "service operation", "implements", "implementation",
    "references", "depends on", "dependency", "interaction",
    "registration procedure", "deregistration", "authentication",
    "authorization", "defined in ts", "specified in ts",
})

_BOTH_PHRASES = (
    "how does", "what is the", "how is", "what does",
    "what does the", "how do",
)

# API name pattern: Nudm_UECM, Nausf_Auth, Namf_Communication, etc.
_API_NAME_RE   = re.compile(r'\bN[a-z]+_\w+')
# CamelCase type names: UeContextId, AmfInfo, UeContextRegistration
_CAMEL_RE      = re.compile(r'\b([A-Z][a-z]+(?:[A-Z][a-z]+)+)\b')
# 3GPP spec references: "TS 29.503", "TS29.502"
_SPEC_ID_RE    = re.compile(r'\bTS\s*(\d{2,3}\.\d{3})', re.IGNORECASE)
# Clause references: "clause 4.1.2", "section 5.3"
_CLAUSE_RE     = re.compile(r'\b(?:clause|section|subclause)\s*([\d.]+)', re.IGNORECASE)


# ── Public API ────────────────────────────────────────────────────────────────

def classify_query(question: str) -> QueryRoute:
    """Return the appropriate data source(s) for this question.

    Priority order:
      1. POSTGRES — explicit schema/endpoint questions
      2. BOTH     — questions about named APIs/procedures needing both sources
      3. CHROMA   — default (semantic spec questions)
    """
    lower = question.lower()

    # Check for POSTGRES triggers first (most specific)
    for kw in _POSTGRES_KEYWORDS:
        if kw in lower:
            return QueryRoute.POSTGRES

    for phrase in _POSTGRES_PHRASES:
        if phrase in lower:
            return QueryRoute.POSTGRES

    # Check for BOTH triggers
    for kw in _BOTH_KEYWORDS:
        if kw in lower:
            return QueryRoute.BOTH

    # Named API pattern (Nudm_UECM etc.) with interrogative → BOTH
    if _API_NAME_RE.search(question):
        return QueryRoute.BOTH

    for phrase in _BOTH_PHRASES:
        if lower.startswith(phrase) or f" {phrase} " in lower:
            return QueryRoute.BOTH

    return QueryRoute.CHROMA


def extract_entities(question: str) -> dict[str, str | None]:
    """Extract structured entities from a question string.

    Returns:
        api_name:   e.g. 'Nudm_UECM'   (None if not found)
        data_type:  e.g. 'UeContextId'  (None if not found)
        spec_id:    e.g. '29.503'       (None if not found)
        clause_id:  e.g. '4.2.1'       (None if not found)
    """
    api_match   = _API_NAME_RE.search(question)
    camel_match = _CAMEL_RE.search(question)
    spec_match  = _SPEC_ID_RE.search(question)
    clause_match = _CLAUSE_RE.search(question)

    return {
        "api_name":  api_match.group(0) if api_match else None,
        "data_type": camel_match.group(1) if camel_match else None,
        "spec_id":   spec_match.group(1) if spec_match else None,
        "clause_id": clause_match.group(1) if clause_match else None,
    }
