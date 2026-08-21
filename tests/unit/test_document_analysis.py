"""Testes de POST /analisarDocumento e do singleton PP-StructureV3."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ENDPOINT = "/analisarDocumento"


def _png_with_text() -> bytes:
    image = Image.new("RGB", (240, 80), "white")
    ImageDraw.Draw(image).text((10, 20), "NOTA FISCAL", fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def mock_document_service() -> MagicMock:
    service = MagicMock()
    service.analyze.return_value = {
        "document": {
            "pages": 1,
            "text": "NOTA FISCAL",
            "blocks": [{"type": "text", "text": "NOTA FISCAL", "bbox": [10, 20, 180, 50], "page": 0}],
            "tables": [],
            "markdown": "NOTA FISCAL",
        },
        "processing": {"engine": "PP-StructureV3", "time_ms": 5, "pp_structure_ms": 4, "parser_ms": 1},
    }
    return service


@pytest.fixture
def document_client(mock_document_service: MagicMock) -> TestClient:
    from app.routes.document_analysis import router

    app = FastAPI()
    app.include_router(router)
    app.state.document_analysis_service = mock_document_service
    text_service = MagicMock()
    text_service.interpret.return_value = "{}"
    app.state.text_service = text_service
    with TestClient(app) as client:
        yield client


def test_valid_image_upload_returns_structured_document(
    document_client: TestClient, mock_document_service: MagicMock
) -> None:
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", _png_with_text(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["document"]["text"] == "NOTA FISCAL"
    assert body["processing"]["engine"] == "PP-StructureV3"
    mock_document_service.analyze.assert_called_once()


def test_unsupported_format_returns_400(document_client: TestClient) -> None:
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.txt", b"texto", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["success"] is False


def test_empty_file_returns_400(document_client: TestClient) -> None:
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", b"", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["success"] is False


def test_image_text_is_returned_in_reading_order(
    document_client: TestClient, mock_document_service: MagicMock
) -> None:
    mock_document_service.analyze.return_value["document"]["text"] = "EMITENTE\nVALOR TOTAL"
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", _png_with_text(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["document"]["text"] == "EMITENTE\nVALOR TOTAL"


def test_document_table_is_preserved_separately(
    document_client: TestClient, mock_document_service: MagicMock
) -> None:
    mock_document_service.analyze.return_value["document"]["tables"] = [{
        "rows": [["BASE DE CÁLCULO", "VALOR"], ["74,80", "13,46"]],
        "html": "<table><tr><th>BASE DE CÁLCULO</th><th>VALOR</th></tr></table>",
        "page": 0,
    }]
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", _png_with_text(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["document"]["tables"][0]["rows"][1] == ["74,80", "13,46"]


def test_temporary_upload_is_removed(
    document_client: TestClient, mock_document_service: MagicMock, monkeypatch, tmp_path: Path
) -> None:
    import app.utils.upload_handler as upload_handler

    monkeypatch.setattr(upload_handler, "get_uploads_dir", lambda: str(tmp_path))

    def assert_file_exists(path: Path) -> dict:
        assert path.exists()
        return mock_document_service.analyze.return_value

    mock_document_service.analyze.side_effect = assert_file_exists
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", _png_with_text(), "image/png")},
    )

    assert response.status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_service_loads_pp_structure_once_and_reuses_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.document_analysis_service import DocumentAnalysisService

    created: list[object] = []

    class FakePPStructureV3:
        def __init__(self, **kwargs) -> None:
            created.append(self)

        def predict(self, input: str):
            return [{"overall_ocr_res": {"rec_texts": ["texto"]}}]

    paddleocr = types.ModuleType("paddleocr")
    paddleocr.PPStructureV3 = FakePPStructureV3
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)

    service = DocumentAnalysisService()
    service.load_model()
    service.load_model()

    assert len(created) == 1
    assert service.is_available is True


def test_service_parses_blocks_tables_and_markdown() -> None:
    from app.services.document_analysis_service import DocumentAnalysisService

    pipeline = MagicMock()
    pipeline.predict.return_value = [{
        "parsing_res_list": [
            {"block_label": "text", "block_content": "EMITENTE", "block_bbox": [10, 10, 80, 30]},
            {"block_label": "text", "block_content": "VALOR TOTAL", "block_bbox": [10, 40, 100, 60]},
        ],
        "table_res_list": [{
            "bbox": [10, 70, 200, 130],
            "pred_html": "<table><tr><th>BASE</th><th>VALOR</th></tr><tr><td>74,80</td><td>13,46</td></tr></table>",
        }],
        "markdown": {"markdown_texts": ["# Nota", "| BASE | VALOR |"]},
    }]
    service = DocumentAnalysisService()
    service._pipeline = pipeline

    result = service.analyze("conteúdo".encode(), suffix=".png")

    assert result["document"]["text"] == "EMITENTE\nVALOR TOTAL"
    assert result["document"]["blocks"][0]["bbox"] == [10, 10, 80, 30]
    assert result["document"]["tables"][0]["rows"] == [["BASE", "VALOR"], ["74,80", "13,46"]]
    assert result["document"]["markdown"] == "# Nota\n| BASE | VALOR |"


def test_interpreted_document_uses_structured_pp_context(mock_document_service: MagicMock) -> None:
    from app.routes.document_analysis import router

    mock_document_service.analyze.return_value["document"].update({
        "text": "VALOR TOTAL\n74,80",
        "markdown": "| CAMPO | VALOR |\n|---|---|\n| TOTAL | 74,80 |",
        "tables": [{"page": 0, "rows": [["CAMPO", "VALOR"], ["TOTAL", "74,80"]]}],
    })
    text_service = MagicMock()
    text_service.interpret.return_value = '{"valor_total": "74,80"}'
    app = FastAPI()
    app.include_router(router)
    app.state.document_analysis_service = mock_document_service
    app.state.text_service = text_service

    with TestClient(app) as client:
        response = client.post(
            "/analisarDocumentoInterpretado",
            files={"file": ("nota.png", _png_with_text(), "image/png")},
            data={"max_tokens": "4096"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["interpretation"] == {"valor_total": "74,80"}
    structured_context = text_service.interpret.call_args.args[0]
    assert "MARKDOWN DO DOCUMENTO" in structured_context
    assert "LAYOUT DOS BLOCOS EM ORDEM DE LEITURA" in structured_context
    assert "TABELAS DETECTADAS" in structured_context
    assert text_service.interpret.call_args.kwargs["max_tokens"] == 4096


def test_generic_binary_mime_is_validated_by_document_bytes(document_client: TestClient) -> None:
    response = document_client.post(
        ENDPOINT,
        files={"file": ("nota.png", _png_with_text(), "application/octet-stream")},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
