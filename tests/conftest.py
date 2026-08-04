"""
Fixtures compartilhadas para todos os testes da API de transcrição de áudio.

- mock_service: instância simulada do TranscriptionService com is_available=True
- app_client: TestClient do FastAPI com o mock_service injetado em app.state
"""
import sys
import types
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Stub out optional heavy dependencies that are not installed in CI.
# These stubs must be inserted into sys.modules BEFORE any app module is
# imported during test collection, so they are placed at the top of the
# root conftest where pytest loads them first.
# ---------------------------------------------------------------------------

if "qwen_vl_utils" not in sys.modules:
    _qwen_stub = types.ModuleType("qwen_vl_utils")
    _qwen_stub.process_vision_info = MagicMock()  # type: ignore[attr-defined]
    sys.modules["qwen_vl_utils"] = _qwen_stub

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def mock_service() -> MagicMock:
    """
    Mock do TranscriptionService.

    Propriedades/métodos disponíveis por padrão:
      - is_available: True
      - transcribe(path): retorna string vazia
    """
    service = MagicMock()
    service.is_available = True
    service.transcribe.return_value = ""
    return service


@pytest.fixture
def app_client(mock_service: MagicMock) -> TestClient:
    """
    TestClient com a aplicação FastAPI e o mock_service injetado em app.state.

    Importa o router de app.routes apenas quando a fixture é resolvida, de
    forma que erros de import nos módulos de produção apareçam nos testes,
    não na coleta do pytest.
    """
    from app.routes import router  # importação diferida intencional

    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service

    with TestClient(test_app) as client:
        yield client
