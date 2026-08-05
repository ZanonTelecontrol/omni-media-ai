# Feature: image-moderation, Property 3: Qualquer exceção na inferência resulta em HTTP 500
#
# Para qualquer subclasse de Exception lançada pelo VisionService.describe() durante
# o processamento de uma imagem válida, o endpoint SHALL retornar HTTP 500 com corpo
# {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."},
# independentemente do tipo ou mensagem da exceção.
#
# Validates: Requirements 2.12, 12.3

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

# Valid JPEG magic bytes for all requests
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


# Generator: various exception classes that describe() might raise
exception_classes = st.sampled_from(
    [ValueError, RuntimeError, OSError, KeyError, TypeError, Exception]
)


@given(exc_class=exception_classes)
@settings(max_examples=100)
def test_p3_any_inference_exception_returns_500(exc_class):
    """
    Property 3: For any Exception subclass raised by VisionService.describe(),
    the endpoint SHALL return HTTP 500 with success=False and the generic error message.
    """
    vision_service_mock = MagicMock()
    vision_service_mock.describe.side_effect = exc_class("test error")

    app = make_test_app(vision_service_mock)

    with patch("app.routes.vision.save_temp_file") as mock_save, \
         patch("app.routes.vision.remove_temp_file"):
        mock_save.return_value = MagicMock()

        with TestClient(app) as client:
            response = client.post(
                "/descreverImagem",
                files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
            )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == "Erro ao analisar a imagem."
