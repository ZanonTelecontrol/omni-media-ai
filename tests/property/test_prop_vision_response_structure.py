# Feature: image-moderation, Property 1: Resposta 200 estruturalmente correta para imagem válida
#
# Para qualquer imagem com extensão suportada, magic bytes corretos e tamanho ≤ 100 MB,
# a rota POST /descreverImagem SHALL retornar HTTP 200 com corpo contendo
# "success": true, "sensivel": false e "descricao" como string com comprimento maior que zero.
#
# Validates: Requirements 2.4, 2.5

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
    app.include_router(router)
    app.state.vision_service = vision_service_mock

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service_mock

    return app


# Generator: valid JPEG bytes (magic bytes + arbitrary payload)
jpeg_bytes = st.binary(min_size=10).map(lambda b: b"\xFF\xD8\xFF" + b)

# Generator: non-empty, non-blank description strings (a blank/whitespace-only
# description now triggers a 500 in the route, which is out of scope for this
# structural-correctness property).
description_text = st.text(min_size=1, max_size=200).filter(lambda s: s.strip())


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
                "/descreverImagem",
                files={"image": ("photo.jpg", image_content, "image/jpeg")},
            )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["sensivel"] is False
    assert isinstance(body["descricao"], str)
    assert len(body["descricao"]) > 0
