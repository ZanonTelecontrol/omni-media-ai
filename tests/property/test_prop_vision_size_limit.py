# Feature: image-moderation, Property 6: Tamanho acima de 100 MB resulta em 400
#
# Para qualquer conteúdo de arquivo com tamanho em bytes estritamente maior que
# 104.857.600 (100 MB), o endpoint SHALL retornar HTTP 400 com corpo
# {"success": false, "error": "Arquivo inválido."}, e save_temp_file() SHALL
# não ter sido chamado.
#
# Validates: Requirements 2.5

import sys
import types

# Stub qwen_vl_utils before any app imports
if "qwen_vl_utils" not in sys.modules:
    stub = types.ModuleType("qwen_vl_utils")
    stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = stub

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes.vision import router

# Valid JPEG magic bytes — small payload since size is mocked at the handler level
VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 20


def make_test_app(vision_service_mock):
    app = FastAPI()
    app.include_router(router)
    app.state.vision_service = vision_service_mock

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service_mock

    return app


@given(st.just(None))
@settings(max_examples=100)
def test_p6_oversized_file_returns_400_without_disk_write(_):
    """
    Property 6: When the file exceeds 100 MB, the endpoint SHALL return HTTP 400
    with success=False and error "Arquivo inválido.", and save_temp_file SHALL NOT
    have been called.
    """
    vision_service_mock = MagicMock()
    app = make_test_app(vision_service_mock)

    with patch(
        "app.routes.vision.read_and_validate_size",
        side_effect=ValueError("Arquivo excede 100 MB."),
    ), patch("app.routes.vision.save_temp_file") as mock_save, \
       patch("app.routes.vision.remove_temp_file"):

        with TestClient(app) as client:
            response = client.post(
                "/descreverImagem",
                files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
            )

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"] == "Arquivo inválido."
    # save_temp_file must NOT have been called — no disk write on size violation
    mock_save.assert_not_called()
