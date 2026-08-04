# Feature: image-analysis, Property 1: Resposta 200 estruturalmente correta para imagem válida
#
# Para qualquer imagem com extensão suportada, magic bytes corretos e tamanho ≤ 100 MB,
# a rota POST /transcreverImagem SHALL retornar HTTP 200 com corpo contendo
# "success": true e "description" como string com comprimento maior que zero.
#
# Validates: Requirements 1.1

import sys
import types

# Stub qwen_vl_utils before any app imports
if "qwen_vl_utils" not in sys.modules:
    stub = types.ModuleType("qwen_vl_utils")
    stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = stub

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes.vision import router


def make_test_app(vision_service_mock):
    app = FastAPI()
    app.include_router(router, prefix="/vision")
    app.state.vision_service = vision_service_mock
    return app


# Generator: valid JPEG bytes (magic bytes + arbitrary payload)
jpeg_bytes = st.binary(min_size=10).map(lambda b: b"\xFF\xD8\xFF" + b)

# Generator: non-empty description strings
description_text = st.text(min_size=1, max_size=200)


@given(image_content=jpeg_bytes, description=description_text)
@settings(max_examples=100)
def test_p1_response_200_structurally_correct(image_content, description):
    """
    Property 1: For any valid image (valid magic bytes, valid extension, size ≤ 100 MB),
    the endpoint SHALL return HTTP 200 with success=True and a non-empty description string.
    """
    vision_service_mock = MagicMock()
    vision_service_mock.describe.return_value = description

    app = make_test_app(vision_service_mock)

    with patch("app.routes.vision.save_temp_file") as mock_save, \
         patch("app.routes.vision.remove_temp_file"):
        mock_save.return_value = MagicMock()

        with TestClient(app) as client:
            response = client.post(
                "/transcreverImagem",
                files={"image": ("photo.jpg", image_content, "image/jpeg")},
            )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert isinstance(body["description"], str)
    assert len(body["description"]) > 0
