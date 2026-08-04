# Feature: image-analysis, Property 5: Arquivo temporário sempre removido
#
# Para qualquer requisição ao endpoint POST /transcreverImagem, independentemente
# de ter resultado em sucesso (HTTP 200) ou qualquer tipo de erro durante o
# processamento (após a gravação do arquivo temporário), remove_temp_file() SHALL
# ter sido chamado exatamente uma vez ao final da execução.
#
# Validates: Requirements 1.7, 1.8

import sys
import types

# Stub qwen_vl_utils before any app imports
if "qwen_vl_utils" not in sys.modules:
    stub = types.ModuleType("qwen_vl_utils")
    stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = stub

from unittest.mock import MagicMock, patch, call

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes.vision import router

# Valid JPEG magic bytes for all requests
VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 20


def make_test_app(vision_service_mock):
    app = FastAPI()
    app.include_router(router, prefix="/vision")
    app.state.vision_service = vision_service_mock
    return app


@given(should_succeed=st.booleans())
@settings(max_examples=100)
def test_p5_temp_file_always_removed(should_succeed):
    """
    Property 5: Regardless of whether the request succeeds or fails during inference,
    remove_temp_file() SHALL be called exactly once.
    """
    vision_service_mock = MagicMock()

    if should_succeed:
        vision_service_mock.describe.return_value = "description"
    else:
        vision_service_mock.describe.side_effect = Exception("fail")

    app = make_test_app(vision_service_mock)

    fake_path = MagicMock()

    with patch("app.routes.vision.save_temp_file", return_value=fake_path), \
         patch("app.routes.vision.remove_temp_file") as mock_remove:

        with TestClient(app) as client:
            client.post(
                "/transcreverImagem",
                files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
            )

    # remove_temp_file must have been called exactly once, with the temp path
    assert mock_remove.call_count == 1
    assert mock_remove.call_args == call(fake_path)
