"""3GPP OpenAPI YAML parser.

Parses OpenAPI 3.x YAML files as distributed by 3GPP.
Extracts:
  - API metadata (name, version, base_path, spec_id, release)
  - Data types (components/schemas) with attributes
  - Endpoints (paths) with method, summary, operation_id, clause_ref
  - Clause references from x-3gpp-* vendor extensions
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_VERSION_RE  = re.compile(r'\b(\d+)\.\d+\.\d+')
_SPEC_ID_RE  = re.compile(r'(?:TS|TR)?(\d{5})', re.IGNORECASE)
_EXT_REF_RE  = re.compile(r'([^#]+)#/components/schemas/(\w+)')


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class AttributeRow:
    field_name:   str
    is_mandatory: bool
    field_type:   str | None = None
    ref_spec:     str | None = None
    ref_type:     str | None = None
    description:  str | None = None


@dataclass
class DataTypeRow:
    type_name:   str
    spec_id:     str
    release:     str
    description: str | None         = None
    clause_ref:  str | None         = None
    attributes:  list[AttributeRow] = field(default_factory=list)


@dataclass
class EndpointRow:
    path:         str
    method:       str
    operation_id: str | None = None
    summary:      str | None = None
    clause_ref:   str | None = None


@dataclass
class ParsedYaml:
    api_name:    str
    spec_id:     str
    release:     str
    version:     str
    base_path:   str
    endpoints:   list[EndpointRow]  = field(default_factory=list)
    data_types:  list[DataTypeRow]  = field(default_factory=list)


# ── Public API ────────────────────────────────────────────────────────────────

def parse_yaml(
    path: str | Path,
    release: str | None = None,
    hint_filename: str | None = None,
) -> ParsedYaml:
    path = Path(path)
    source_name = hint_filename or path.name
    logger.info("parse_yaml: %s", source_name)

    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)

    if not isinstance(doc, dict):
        raise ValueError(f"Expected a YAML mapping at top level in {source_name}")

    info        = doc.get("info", {})
    version_str = str(info.get("version", ""))
    spec_id     = _infer_spec_id(source_name)

    # externalDocs.description often contains the TS release version (e.g. "version 19.6.0")
    ext_docs    = doc.get("externalDocs") or {}
    ext_desc    = ext_docs.get("description", "")
    inferred_rel = _infer_release(ext_desc) or _infer_release(version_str)
    release     = release or inferred_rel
    base_path   = _extract_base_path(doc)

    parsed = ParsedYaml(
        api_name  = info.get("title", path.stem),
        spec_id   = spec_id,
        release   = release,
        version   = version_str,
        base_path = base_path,
    )

    schemas = doc.get("components", {}).get("schemas", {}) or {}
    parsed.data_types = _parse_schemas(schemas, spec_id, release)

    paths = doc.get("paths", {}) or {}
    parsed.endpoints = _parse_paths(paths)

    logger.info(
        "parse_yaml: %s → %d data_types, %d endpoints",
        path.name, len(parsed.data_types), len(parsed.endpoints),
    )
    return parsed


# ── Schema parsing ────────────────────────────────────────────────────────────

def _parse_schemas(schemas: dict, spec_id: str, release: str) -> list[DataTypeRow]:
    data_types: list[DataTypeRow] = []
    for type_name, schema in schemas.items():
        if not isinstance(schema, dict):
            continue
        dt = DataTypeRow(
            type_name   = type_name,
            spec_id     = spec_id,
            release     = release,
            description = schema.get("description"),
            clause_ref  = _extract_clause_ref(schema),
        )
        # Resolve allOf/anyOf/oneOf before extracting properties
        resolved = _resolve_schema(schema)
        required = set(resolved.get("required") or [])
        props    = resolved.get("properties") or {}
        for field_name, prop_schema in props.items():
            if not isinstance(prop_schema, dict):
                continue
            dt.attributes.append(AttributeRow(
                field_name   = field_name,
                is_mandatory = field_name in required,
                field_type   = _field_type(prop_schema),
                ref_spec     = _ref_spec(prop_schema, spec_id),
                ref_type     = _ref_type(prop_schema),
                description  = prop_schema.get("description"),
            ))
        data_types.append(dt)
    return data_types


def _resolve_schema(schema: dict) -> dict:
    """Flatten allOf/anyOf/oneOf into a single dict of required+properties."""
    resolved: dict = {}
    for combiner in ("allOf", "anyOf", "oneOf"):
        items = schema.get(combiner) or []
        for item in items:
            if not isinstance(item, dict):
                continue
            sub = _resolve_schema(item)
            # Merge required
            if "required" in sub:
                resolved.setdefault("required", [])
                resolved["required"] += sub["required"]
            # Merge properties
            if "properties" in sub:
                resolved.setdefault("properties", {})
                resolved["properties"].update(sub["properties"])
    # Top-level properties override combiners
    if "properties" in schema:
        resolved.setdefault("properties", {})
        resolved["properties"].update(schema["properties"])
    if "required" in schema:
        resolved.setdefault("required", [])
        resolved["required"] += schema["required"]
    return resolved


def _field_type(prop: dict) -> str | None:
    if "$ref" in prop:
        ref = prop["$ref"]
        return ref.split("/")[-1]
    if "type" in prop:
        t = prop["type"]
        if t == "array":
            items = prop.get("items", {})
            inner = _field_type(items) if isinstance(items, dict) else "any"
            return f"array[{inner}]"
        return t
    for combiner in ("allOf", "anyOf", "oneOf"):
        if combiner in prop:
            parts = prop[combiner]
            if isinstance(parts, list) and parts:
                return _field_type(parts[0]) if isinstance(parts[0], dict) else combiner
    return None


def _ref_spec(prop: dict, local_spec: str) -> str | None:
    ref = _get_ref(prop)
    if not ref:
        return None
    m = _EXT_REF_RE.match(ref)
    if not m:
        return None
    filename = m.group(1).split("/")[-1]
    inferred = _infer_spec_id(filename)
    return inferred if inferred != local_spec else None


def _ref_type(prop: dict) -> str | None:
    ref = _get_ref(prop)
    if not ref:
        return None
    if "#" in ref:
        return ref.split("/")[-1]
    return None


def _get_ref(prop: dict) -> str | None:
    if "$ref" in prop:
        return prop["$ref"]
    for combiner in ("allOf", "anyOf", "oneOf"):
        parts = prop.get(combiner) or []
        for p in parts:
            if isinstance(p, dict) and "$ref" in p:
                return p["$ref"]
    items = prop.get("items")
    if isinstance(items, dict) and "$ref" in items:
        return items["$ref"]
    return None


# ── Path parsing ──────────────────────────────────────────────────────────────

_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "options"}


def _parse_paths(paths: dict) -> list[EndpointRow]:
    endpoints: list[EndpointRow] = []
    for path_str, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        for method, op in path_item.items():
            if method not in _HTTP_METHODS:
                continue
            if not isinstance(op, dict):
                continue
            endpoints.append(EndpointRow(
                path         = path_str,
                method       = method.upper(),
                operation_id = op.get("operationId"),
                summary      = op.get("summary"),
                clause_ref   = _extract_clause_ref(op),
            ))
    return endpoints


# ── Utilities ─────────────────────────────────────────────────────────────────

def _infer_spec_id(filename: str) -> str:
    """Extract spec ID from 3GPP filename conventions.

    Examples:
      '29503-j60.docx'            → '29.503'
      'TS29503_Nudm_UECM.yaml'   → '29.503'
    """
    m = _SPEC_ID_RE.search(filename)
    if m:
        digits = m.group(1)
        return f"{digits[:2]}.{digits[2:]}"
    return filename.split(".")[0]


def _infer_release(version_str: str) -> str | None:
    """Search for a two-digit major version ≥ 15 in a string.

    Matches '19.6.0', 'version 17.4.0', etc.
    Returns None if not found (caller falls back to next source).
    Single-digit major versions (1.x.x API semver) are intentionally excluded.
    """
    for m in _VERSION_RE.finditer(version_str):
        major = int(m.group(1))
        if major >= 15:
            return f"Rel-{major}"
    return None


def _extract_base_path(doc: dict) -> str:
    servers = doc.get("servers") or []
    for server in servers:
        url = server.get("url", "")
        if url:
            return url
    return ""


def _extract_clause_ref(obj: dict) -> str | None:
    """Extract 3GPP clause reference from x-3gpp-* vendor extensions."""
    for key, val in obj.items():
        if key.startswith("x-3gpp") or key.startswith("x-3GPP"):
            if isinstance(val, str):
                return val
            if isinstance(val, dict):
                return val.get("clause") or val.get("clauseRef")
    return None
