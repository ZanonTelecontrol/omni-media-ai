# Feature: audio-transcription-api, Property 7: Resposta de sucesso sempre tem estrutura canônica
"""
**Validates: Requirements 2.4**

Property 7: For any transcription result text (including empty string, unicode,
special chars), the HTTP response must be HTTP 200 with exact structure
{"success": true, "texto": <string>}.
"""
from io import BytesIO
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes import router
from app.utils.upload_handler import UPLOADS_DIR


@settings(max_examples=100)
@given(transcription_text=st.text())
def test_success_response_has_canonical_structure(transcription_text: str):
    """
    Property 7: Resposta de sucesso sempre tem estrutura canônica.

    For any string returned by transcribe(), the endpoint must respond with
    HTTP 200 and a body that contains exactly {"success": true, "texto": <string>}.
    """
    # Setup: mock service returning the generated transcription text
    mock_service = MagicMock()
    mock_service.is_available = True
    mock_service.transcribe.return_value = transcription_text

    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    with TestClient(test_app) as client:
        files = {"audio": ("test.wav", BytesIO(b"audio content"), "audio/wav")}
        response = client.post("/transcreverAudio", files=files)

    # Property assertions
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert "texto" in body
    assert isinstance(body["texto"], str)
    assert body["texto"] == transcription_text
    # Ensure no extra keys are present in the response body
    assert set(body.keys()) == {"success", "texto", "cpf", "cnpj", "rg"}
    assert isinstance(body["cpf"], list)
    assert isinstance(body["cnpj"], list)
    assert isinstance(body["rg"], list)


# Feature: document-extraction, Property 6: Estrutura canônica da resposta de sucesso HTTP
@settings(max_examples=100)
@given(transcription_text=st.text())
def test_property_6_canonical_http_response_structure(transcription_text: str):
    """
    **Validates: Requirements 1.5, 2.5, 3.5, 4.1, 4.2**

    Property 6: For any text returned by TranscriptionService, the HTTP response
    must have status 200 and a JSON body with exactly the five canonical fields:
    success (bool True), texto (str), cpf (list), cnpj (list), rg (list).
    No additional fields and no missing fields are allowed.
    """
    # Setup: mock service returning the generated transcription text
    mock_service = MagicMock()
    mock_service.is_available = True
    mock_service.transcribe.return_value = transcription_text

    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    with TestClient(test_app) as client:
        files = {"audio": ("test.wav", BytesIO(b"audio content"), "audio/wav")}
        response = client.post("/transcreverAudio", files=files)

    # Property 6 assertions
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert isinstance(body["texto"], str)
    assert set(body.keys()) == {"success", "texto", "cpf", "cnpj", "rg"}
    assert isinstance(body["cpf"], list)
    assert isinstance(body["cnpj"], list)
    assert isinstance(body["rg"], list)
