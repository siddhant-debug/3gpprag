"""ZIP handler for 3GPP spec archives.

Extracts ZIP in memory (no temp files), routes each contained file:
  .docx → parse_docx
  .yaml / .yml → parse_yaml

If a DOCX filename yields no inferrable spec_id, the file is skipped
and its name is appended to the errors list (caller reports via IngestResponse).

Returns: (all_clauses, all_parsed_yamls, skipped_filenames)
"""
from __future__ import annotations

import io
import logging
import re
import tempfile
import zipfile
from pathlib import Path

from parsers.chunker import Clause
from parsers.yaml_parser import ParsedYaml, parse_yaml, _infer_spec_id

logger = logging.getLogger(__name__)

_SPEC_ID_RE = re.compile(r'(?:TS|TR)?(\d{5})', re.IGNORECASE)
_IGNORE_RE  = re.compile(r'(__MACOSX|\.DS_Store|Thumbs\.db)', re.IGNORECASE)


def extract_and_route(
    zip_bytes: bytes,
    release: str,
) -> tuple[list[Clause], list[ParsedYaml], list[str]]:
    """Extract ZIP from memory and route each file to the correct parser.

    Returns:
        clauses:  all Clause objects from all DOCX files
        yamls:    all ParsedYaml objects from all YAML files
        skipped:  filenames that could not be processed (unknown spec_id or error)
    """
    clauses: list[Clause]     = []
    yamls:   list[ParsedYaml] = []
    skipped: list[str]        = []

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Not a valid ZIP file: {exc}") from exc

    with zf:
        names = [
            n for n in zf.namelist()
            if not _IGNORE_RE.search(n) and not n.endswith("/")
        ]
        logger.info("zip_handler: %d files in archive", len(names))

        for name in names:
            basename = Path(name).name
            suffix   = Path(name).suffix.lower()

            if suffix == ".docx":
                file_clauses, skip = _handle_docx(zf, name, basename, release)
                clauses.extend(file_clauses)
                if skip:
                    skipped.append(basename)

            elif suffix in (".yaml", ".yml"):
                file_yamls, skip = _handle_yaml(zf, name, basename, release)
                yamls.extend(file_yamls)
                if skip:
                    skipped.append(basename)

            else:
                logger.debug("zip_handler: skipping unsupported file %r", name)

    logger.info(
        "zip_handler: done — %d clauses, %d yamls, %d skipped",
        len(clauses), len(yamls), len(skipped),
    )
    return clauses, yamls, skipped


def _handle_docx(
    zf: zipfile.ZipFile,
    name: str,
    basename: str,
    release: str,
) -> tuple[list[Clause], bool]:
    from parsers.docx_parser import parse_docx  # local import to avoid circular

    spec_id = infer_spec_id(basename)
    if spec_id is None:
        logger.warning(
            "zip_handler: cannot infer spec_id from %r — skipping", basename
        )
        return [], True

    try:
        data = zf.read(name)
        # parse_docx requires a real file path; write to a temp file
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            clauses = parse_docx(tmp_path, spec_id=spec_id, release=release)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return clauses, False
    except Exception as exc:
        logger.error("zip_handler: error parsing DOCX %r: %s", basename, exc)
        return [], True


def _handle_yaml(
    zf: zipfile.ZipFile,
    name: str,
    basename: str,
    release: str,
) -> tuple[list[ParsedYaml], bool]:
    try:
        data = zf.read(name)
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            parsed = parse_yaml(tmp_path, release=release, hint_filename=basename)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return [parsed], False
    except Exception as exc:
        logger.error("zip_handler: error parsing YAML %r: %s", basename, exc)
        return [], True


def infer_spec_id(filename: str) -> str | None:
    """Extract 3GPP spec ID from filename. Returns None if not inferrable.

    3GPP naming conventions:
      '29503-j60.docx'           → '29.503'
      'TS29503_Nudm_UECM.yaml'   → '29.503'
      'TS29503.yaml'             → '29.503'
    """
    m = _SPEC_ID_RE.search(filename)
    if not m:
        return None
    digits = m.group(1)
    return f"{digits[:2]}.{digits[2:]}"
