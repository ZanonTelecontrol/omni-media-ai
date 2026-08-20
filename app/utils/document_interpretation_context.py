"""Contexto estruturado para interpretação de documentos extraídos pelo PP-StructureV3."""

from __future__ import annotations

import json
from typing import Any


def build_document_interpretation_context(document: dict[str, Any]) -> str:
    """Monta contexto compacto: conteúdo em Markdown, geometria dos blocos e tabelas."""
    sections = [f"DOCUMENTO ESTRUTURADO — {document.get('pages', 0)} página(s)"]
    markdown = str(document.get("markdown") or "").strip()
    has_markdown = bool(markdown)

    if markdown:
        sections.append("MARKDOWN DO DOCUMENTO:\n" + markdown)

    blocks = []
    for block in document.get("blocks", []):
        if not isinstance(block, dict):
            continue
        keys = ("page", "type", "bbox") if has_markdown else ("page", "type", "text", "bbox")
        blocks.append({key: block[key] for key in keys if key in block})
    if blocks:
        sections.append("LAYOUT DOS BLOCOS EM ORDEM DE LEITURA:\n" + json.dumps(blocks, ensure_ascii=False))

    tables = []
    for table in document.get("tables", []):
        if isinstance(table, dict):
            tables.append({key: table[key] for key in ("page", "bbox", "rows") if key in table})
    if tables:
        sections.append("TABELAS DETECTADAS:\n" + json.dumps(tables, ensure_ascii=False))

    if not has_markdown:
        text = str(document.get("text") or "").strip()
        if text:
            sections.append("TEXTO RECONSTRUÍDO:\n" + text)

    return "\n\n".join(sections)
