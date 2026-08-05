"""
Testes unitários para app/routes/analysis.py.

Cobre: sucesso com documento (CPF encontrado -> tipo="documento"), sucesso com
imagem comum, texto vazio -> tipo="imagem" e listas vazias, OSError na gravação
-> 507, exceção do OCR -> 500, exceção de extract_documents -> 500.

Requirements: 1.4, 1.6, 1.7, 1.12, 6.5, 6.11
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.utils.error_handlers import MSG_IMAGE_ERROR

# ---------------------------------------------------------------------------
# Conteúdo de imagem sintética para testes (JPEG válido)
# ---------------------------------------------------------------------------
VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 100

ENDPOINT = "/extrairTextoImagem"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_safety_service() -> MagicMock:
    """Mock do SafetyService: disponível e sempre classificando como SFW."""
    service = MagicMock()
    service.is_available = True
    service.classify.return_value = ("sfw", 0.1)
    return service


@pytest.fixture
def mock_ocr_service() -> MagicMock:
    """Mock do OcrService com extract_text() configurável por teste."""
    service = MagicMock()
    service.extract_text.return_value = ""
    return service


@pytest.fixture
def analysis_client(
    mock_safety_service: MagicMock, mock_ocr_service: MagicMock
) -> TestClient:
    """
    TestClient com a aplicação FastAPI e os mocks de SafetyService/OcrService
    injetados em app.state. Importação do router é deferida para que erros de
    import apareçam nos testes.
    """
    from app.routes.analysis import router

    app = FastAPI()
    app.include_router(router)
    app.state.safety_service = mock_safety_service
    app.state.ocr_service = mock_ocr_service
    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------------------
# 1. Sucesso com documento (CPF encontrado) -> tipo="documento"
# ---------------------------------------------------------------------------


def test_success_with_document_returns_tipo_documento(
    analysis_client: TestClient, mock_ocr_service: MagicMock
) -> None:
    """
    Quando extract_documents() encontra CPF, a resposta deve ter tipo="documento"
    e o campo "cpf" populado, com status 200 e sensivel=False.
    Requirements: 1.4, 6.5
    """
    mock_ocr_service.extract_text.return_value = "CPF: 123.456.789-09"

    with patch(
        "app.routes.analysis.extract_documents",
        return_value={"cpf": ["12345678909"], "cnpj": [], "rg": []},
    ) as mock_extract, patch(
        "app.routes.analysis.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.analysis.remove_temp_file"):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["sensivel"] is False
    assert body["tipo"] == "documento"
    assert body["texto"] == "CPF: 123.456.789-09"
    assert body["cpf"] == ["12345678909"]
    assert body["cnpj"] == []
    assert body["rg"] == []
    mock_extract.assert_called_once_with("CPF: 123.456.789-09")


# ---------------------------------------------------------------------------
# 2. Sucesso com imagem comum -> tipo="imagem"
# ---------------------------------------------------------------------------


def test_success_with_common_image_returns_tipo_imagem(
    analysis_client: TestClient, mock_ocr_service: MagicMock
) -> None:
    """
    Quando extract_documents() não encontra nenhum documento e o texto não
    atinge o mínimo de caracteres para ser considerado documento, a resposta
    deve ter tipo="imagem".
    Requirements: 1.4
    """
    mock_ocr_service.extract_text.return_value = "abc"

    with patch(
        "app.routes.analysis.extract_documents",
        return_value={"cpf": [], "cnpj": [], "rg": []},
    ), patch(
        "app.routes.analysis.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.analysis.remove_temp_file"):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["sensivel"] is False
    assert body["tipo"] == "imagem"
    assert body["texto"] == "abc"
    assert body["cpf"] == []
    assert body["cnpj"] == []
    assert body["rg"] == []


# ---------------------------------------------------------------------------
# 3. Texto vazio -> tipo="imagem" e listas vazias
# ---------------------------------------------------------------------------


def test_empty_ocr_text_returns_tipo_imagem_and_empty_lists(
    analysis_client: TestClient, mock_ocr_service: MagicMock
) -> None:
    """
    Quando OcrService.extract_text() retorna string vazia, tipo deve ser
    "imagem" e cpf/cnpj/rg devem ser listas vazias, para qualquer valor de
    OCR_DOCUMENT_MIN_CHARS (inclusive zero).
    Requirements: 1.12, 6.11
    """
    mock_ocr_service.extract_text.return_value = ""

    with patch(
        "app.routes.analysis.extract_documents",
        return_value={"cpf": [], "cnpj": [], "rg": []},
    ) as mock_extract, patch(
        "app.routes.analysis.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.analysis.remove_temp_file"):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["sensivel"] is False
    assert body["tipo"] == "imagem"
    assert body["texto"] == ""
    assert body["cpf"] == []
    assert body["cnpj"] == []
    assert body["rg"] == []
    mock_extract.assert_called_once_with("")


# ---------------------------------------------------------------------------
# 4. OSError na gravação do Arquivo Temporário -> 507
# ---------------------------------------------------------------------------


def test_save_temp_file_oserror_returns_507(analysis_client: TestClient) -> None:
    """
    Quando save_temp_file levanta OSError (disco cheio, permissão negada),
    o endpoint deve retornar 507 com {"success": false, "sensivel": false,
    "error": MSG_IMAGE_ERROR}.
    Requirements: 1.6
    """
    with patch(
        "app.routes.analysis.save_temp_file",
        side_effect=OSError("No space left on device"),
    ):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 507
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR


# ---------------------------------------------------------------------------
# 5. Exceção do OCR -> 500
# ---------------------------------------------------------------------------


def test_ocr_exception_returns_500(
    analysis_client: TestClient, mock_ocr_service: MagicMock
) -> None:
    """
    Quando OcrService.extract_text() levanta exceção após o gate SFW, o
    endpoint deve retornar 500 com {"success": false, "sensivel": false,
    "error": MSG_IMAGE_ERROR}.
    Requirements: 1.7
    """
    mock_ocr_service.extract_text.side_effect = RuntimeError("Falha no OCR.")

    with patch(
        "app.routes.analysis.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.analysis.remove_temp_file"):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR


# ---------------------------------------------------------------------------
# 6. Exceção de extract_documents -> 500
# ---------------------------------------------------------------------------


def test_extract_documents_exception_returns_500(
    analysis_client: TestClient, mock_ocr_service: MagicMock
) -> None:
    """
    Quando extract_documents() levanta exceção após o gate SFW e o OCR bem
    sucedido, o endpoint deve retornar 500 com {"success": false,
    "sensivel": false, "error": MSG_IMAGE_ERROR}, sem as chaves tipo/texto/
    cpf/cnpj/rg.
    Requirements: 6.11
    """
    mock_ocr_service.extract_text.return_value = "algum texto"

    with patch(
        "app.routes.analysis.extract_documents",
        side_effect=RuntimeError("Falha na extração."),
    ), patch(
        "app.routes.analysis.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.analysis.remove_temp_file"):
        response = analysis_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR
    assert "tipo" not in body
    assert "texto" not in body
    assert "cpf" not in body
    assert "cnpj" not in body
    assert "rg" not in body
