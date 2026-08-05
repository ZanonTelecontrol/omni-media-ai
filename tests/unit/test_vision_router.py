"""
Testes unitários para app/routes/vision.py.

Cobre: campo image ausente, extensão inválida, conteúdo vazio,
falha de disco (OSError → 507), exceção na inferência (500),
fluxo de sucesso (200) e cleanup via remove_temp_file.

Requirements: 1.2, 1.6, 1.10, 4.2, 4.3, 5.4
"""

import sys
import types

# ---------------------------------------------------------------------------
# Stub para qwen_vl_utils (não disponível no ambiente de testes)
# ---------------------------------------------------------------------------
if "qwen_vl_utils" not in sys.modules:
    stub = types.ModuleType("qwen_vl_utils")
    stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = stub

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.utils.error_handlers import MSG_IMAGE_INVALID, MSG_IMAGE_ERROR

# ---------------------------------------------------------------------------
# Conteúdo de imagem sintética para testes
# ---------------------------------------------------------------------------
VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 100
VALID_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100

ENDPOINT = "/descreverImagem"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_vision_service() -> MagicMock:
    """Mock do VisionService com is_available=True e describe() configurado."""
    service = MagicMock()
    service.is_available = True
    service.describe.return_value = "Descrição da imagem gerada pelo mock."
    return service


@pytest.fixture
def mock_safety_service() -> MagicMock:
    """Mock do SafetyService com is_available=True e classify() sempre SFW."""
    service = MagicMock()
    service.is_available = True
    service.classify.return_value = ("sfw", 0.1)
    return service


@pytest.fixture
def vision_client(
    mock_vision_service: MagicMock, mock_safety_service: MagicMock
) -> TestClient:
    """
    TestClient com a aplicação FastAPI, o mock do VisionService e o mock do
    SafetyService injetados. Importação do router é deferida para que erros
    de import apareçam nos testes.
    """
    from app.routes.vision import router

    app = FastAPI()
    app.include_router(router)
    app.state.vision_service = mock_vision_service
    app.state.safety_service = mock_safety_service
    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------------------
# 1. Campo `image` ausente → 400
# ---------------------------------------------------------------------------


def test_missing_image_field_returns_400(vision_client: TestClient) -> None:
    """
    POST sem o campo 'image' deve retornar 400 com
    {"success": false, "error": MSG_IMAGE_INVALID}.
    Requirements: 2.5
    """
    response = vision_client.post(ENDPOINT)
    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"] == MSG_IMAGE_INVALID


# ---------------------------------------------------------------------------
# 2. Extensão inválida → 400
# ---------------------------------------------------------------------------


def test_invalid_extension_returns_400(vision_client: TestClient) -> None:
    """
    Arquivo com extensão .bmp (não suportada) deve retornar 400 com
    {"success": false, "error": "Arquivo inválido."}.
    Requirements: 1.3, 5.1
    """
    response = vision_client.post(
        ENDPOINT,
        files={"image": ("photo.bmp", VALID_JPEG, "image/bmp")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"] == MSG_IMAGE_INVALID


# ---------------------------------------------------------------------------
# 3. Conteúdo vazio (0 bytes) → 400
# ---------------------------------------------------------------------------


def test_empty_content_returns_400(vision_client: TestClient) -> None:
    """
    Arquivo com extensão válida mas conteúdo vazio (0 bytes) deve retornar 400
    — validate_magic_bytes levanta ValueError para conteúdo sem assinatura válida.
    Requirements: 1.6
    """
    response = vision_client.post(
        ENDPOINT,
        files={"image": ("photo.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"] == MSG_IMAGE_INVALID


# ---------------------------------------------------------------------------
# 4. save_temp_file levanta OSError → 507
# ---------------------------------------------------------------------------


def test_save_temp_file_oserror_returns_507(vision_client: TestClient) -> None:
    """
    Quando save_temp_file levanta OSError (disco cheio, permissão negada),
    o endpoint deve retornar 507 com {"success": false, "error": MSG_IMAGE_ERROR}.
    Requirements: 1.10
    """
    with patch(
        "app.routes.vision.save_temp_file",
        side_effect=OSError("No space left on device"),
    ):
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 507
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR


# ---------------------------------------------------------------------------
# 5. describe() levanta RuntimeError → 500
# ---------------------------------------------------------------------------


def test_describe_runtime_error_returns_500(
    vision_client: TestClient, mock_vision_service: MagicMock
) -> None:
    """
    Quando VisionService.describe() levanta RuntimeError, o endpoint deve
    retornar 500 com {"success": false, "error": MSG_IMAGE_ERROR}.
    Requirements: 4.2
    """
    mock_vision_service.describe.side_effect = RuntimeError("Modelo não disponível.")

    with patch("app.routes.vision.save_temp_file", return_value=MagicMock()):
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR


# ---------------------------------------------------------------------------
# 6. describe() levanta ValueError → 500
# ---------------------------------------------------------------------------


def test_describe_value_error_returns_500(
    vision_client: TestClient, mock_vision_service: MagicMock
) -> None:
    """
    Quando VisionService.describe() levanta ValueError (arquivo indecodificável),
    o endpoint deve retornar 500 com {"success": false, "error": MSG_IMAGE_ERROR}.
    Requirements: 4.2
    """
    mock_vision_service.describe.side_effect = ValueError("Imagem indecodificável.")

    with patch("app.routes.vision.save_temp_file", return_value=MagicMock()):
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR


# ---------------------------------------------------------------------------
# 7. Fluxo de sucesso com JPEG válido → 200
# ---------------------------------------------------------------------------


def test_success_flow_jpeg_returns_200(
    vision_client: TestClient, mock_vision_service: MagicMock
) -> None:
    """
    Envio de JPEG válido com VisionService.describe() retornando texto deve
    resultar em HTTP 200 com {"success": true, "sensivel": false, "descricao": "<texto>"}.
    Requirements: 4.3
    """
    expected_description = "Descrição da imagem gerada pelo mock."
    mock_vision_service.describe.return_value = expected_description

    with patch(
        "app.routes.vision.save_temp_file", return_value=MagicMock()
    ), patch("app.routes.vision.remove_temp_file"):
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["sensivel"] is False
    assert body["descricao"] == expected_description


# ---------------------------------------------------------------------------
# 8. Spy em remove_temp_file — cleanup após sucesso
# ---------------------------------------------------------------------------


def test_remove_temp_file_called_on_success(
    vision_client: TestClient, mock_vision_service: MagicMock
) -> None:
    """
    Após uma requisição bem-sucedida, remove_temp_file deve ter sido chamado
    exatamente uma vez (cleanup garantido pelo bloco finally).
    Requirements: 5.4
    """
    fake_path = MagicMock()

    with patch(
        "app.routes.vision.save_temp_file", return_value=fake_path
    ), patch("app.routes.vision.remove_temp_file") as mock_remove:
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 200
    mock_remove.assert_called_once_with(fake_path)


# ---------------------------------------------------------------------------
# 9. Spy em remove_temp_file — cleanup após describe() falhar
# ---------------------------------------------------------------------------


def test_remove_temp_file_called_on_describe_failure(
    vision_client: TestClient, mock_vision_service: MagicMock
) -> None:
    """
    Mesmo quando describe() levanta exceção (500), remove_temp_file deve ser
    chamado exatamente uma vez — o bloco finally garante o cleanup.
    Requirements: 5.4
    """
    mock_vision_service.describe.side_effect = RuntimeError("Falha na inferência.")
    fake_path = MagicMock()

    with patch(
        "app.routes.vision.save_temp_file", return_value=fake_path
    ), patch("app.routes.vision.remove_temp_file") as mock_remove:
        response = vision_client.post(
            ENDPOINT,
            files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
        )

    assert response.status_code == 500
    mock_remove.assert_called_once_with(fake_path)
