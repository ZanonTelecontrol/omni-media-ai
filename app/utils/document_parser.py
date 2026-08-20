"""Normalização genérica da saída do PP-StructureV3 para o contrato HTTP."""

from __future__ import annotations

from collections.abc import Mapping
from html.parser import HTMLParser
from typing import Any


class _TableHTMLParser(HTMLParser):
    """Extrai linhas e células de uma tabela HTML sem dependências adicionais."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def parse_document_results(results: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Converte resultados de páginas PP-StructureV3 em JSON simples e estável."""
    all_blocks: list[dict[str, Any]] = []
    all_tables: list[dict[str, Any]] = []
    page_texts: list[str] = []
    page_markdowns: list[str] = []

    for page_index, result in enumerate(results):
        blocks = _extract_blocks(result, page_index)
        tables = _extract_tables(result, page_index)
        text = _rebuild_page_text(blocks, result)
        markdown = _extract_markdown(result)

        all_blocks.extend(blocks)
        all_tables.extend(tables)
        if text:
            page_texts.append(text)
        if markdown:
            page_markdowns.append(markdown)

    return {
        "pages": len(results),
        "text": "\n\n".join(page_texts),
        "blocks": all_blocks,
        "tables": all_tables,
        "markdown": "\n\n".join(page_markdowns),
    }


def _extract_blocks(result: Mapping[str, Any], page_index: int) -> list[dict[str, Any]]:
    raw_blocks = _as_list(result.get("parsing_res_list") or result.get("blocks"))
    blocks = [_normalize_block(item, page_index) for item in raw_blocks if isinstance(item, Mapping)]
    blocks = [block for block in blocks if block]
    if blocks:
        return blocks

    layout = _mapping(result.get("layout_det_res"))
    boxes = _as_list(layout.get("boxes") or layout.get("bboxes"))
    labels = _as_list(layout.get("labels") or layout.get("types"))
    return [
        {"type": str(labels[index]) if index < len(labels) else "block", "bbox": _bbox(box), "page": page_index}
        for index, box in enumerate(boxes)
        if _bbox(box) is not None
    ]


def _normalize_block(item: Mapping[str, Any], page_index: int) -> dict[str, Any] | None:
    block_type = item.get("block_label") or item.get("type") or item.get("label") or "block"
    text = item.get("block_content") or item.get("text") or item.get("content") or ""
    bbox = _bbox(item.get("block_bbox") or item.get("bbox") or item.get("box"))
    block: dict[str, Any] = {"type": str(block_type), "page": page_index}
    if text:
        block["text"] = _text(text)
    if bbox is not None:
        block["bbox"] = bbox
    return block if len(block) > 2 else None


def _extract_tables(result: Mapping[str, Any], page_index: int) -> list[dict[str, Any]]:
    raw_tables = _as_list(result.get("table_res_list") or result.get("tables"))
    tables: list[dict[str, Any]] = []
    for item in raw_tables:
        if not isinstance(item, Mapping):
            continue
        html = item.get("pred_html") or item.get("html") or item.get("table_html")
        rows = _table_rows(html)
        if not rows:
            ocr = _mapping(item.get("table_ocr_pred") or item.get("ocr_result"))
            texts = [_text(value) for value in _as_list(ocr.get("rec_texts") or ocr.get("texts"))]
            rows = [texts] if texts else []

        table: dict[str, Any] = {"rows": rows, "page": page_index}
        bbox = _bbox(item.get("bbox") or item.get("table_bbox") or item.get("box"))
        if bbox is not None:
            table["bbox"] = bbox
        if html:
            table["html"] = str(html)
        tables.append(table)
    return tables


def _rebuild_page_text(blocks: list[dict[str, Any]], result: Mapping[str, Any]) -> str:
    block_text = [block["text"] for block in blocks if block.get("text")]
    if block_text:
        return "\n".join(block_text)

    ocr = _mapping(result.get("overall_ocr_res") or result.get("ocr_res"))
    texts = ocr.get("rec_texts") or ocr.get("texts")
    return "\n".join(_text(value) for value in _as_list(texts) if _text(value))


def _extract_markdown(result: Mapping[str, Any]) -> str:
    markdown = result.get("markdown") or result.get("markdown_res") or ""
    if isinstance(markdown, Mapping):
        markdown = (
            markdown.get("markdown_texts")
            or markdown.get("markdown_text")
            or markdown.get("text")
            or ""
        )
    if isinstance(markdown, list):
        return "\n".join(_text(value) for value in markdown if _text(value))
    return _text(markdown)


def _table_rows(html: Any) -> list[list[str]]:
    if not html:
        return []
    parser = _TableHTMLParser()
    try:
        parser.feed(str(html))
    except Exception:
        return []
    return parser.rows


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(_text(item) for item in value if _text(item))
    return str(value).strip() if value is not None else ""


def _bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
        return list(value)
    return None
