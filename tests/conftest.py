"""
Fixtures compartilhadas para todos os testes da API.

- mock_service: instância simulada do TranscriptionService com is_available=True
- app_client: TestClient do FastAPI com o mock_service injetado em app.state
- mock_safety_service / mock_ocr_service / mock_vision_service: serviços de
  moderação simulados
- moderation_client: TestClient com os routers de análise e visão sem prefixo
- call_log + CANONICAL_ORDER: registrador de invocações do pipeline
"""
import importlib
import importlib.machinery
import os
import sys
import types
from unittest.mock import MagicMock

# O padrão de produção é `local_audio` (só transcrição). A suíte exercita a
# stack local completa, então fixamos `local` antes de qualquer import de `app`
# (app.main lê o perfil em tempo de import). `setdefault` respeita override externo.
os.environ.setdefault("APP_RUNTIME", "local")

# Token obrigatório no boot de app.main e nas rotas de transcrição.
# Valor só de teste — nunca é segredo de produção.
TEST_API_KEY = "test-transcription-api-key"
os.environ.setdefault("TRANSCRIPTION_API_KEY", TEST_API_KEY)
API_KEY_HEADERS = {"X-API-Key": TEST_API_KEY}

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

for _name, _attrs in (
    ("onnxruntime", {"InferenceSession": MagicMock(), "SessionOptions": MagicMock()}),
    (
        "pytesseract",
        {
            "image_to_string": MagicMock(return_value=""),
            "get_languages": MagicMock(return_value=["por", "eng"]),
            "get_tesseract_version": MagicMock(return_value="5.3.0"),
        },
    ),
):
    if _name not in sys.modules:
        _stub = types.ModuleType(_name)
        # __spec__ precisa existir: importlib.util.find_spec() levanta
        # ValueError para módulos em sys.modules sem spec, e o torch varre
        # sys.modules com find_spec ao importar torch._dynamo.
        _stub.__spec__ = importlib.machinery.ModuleSpec(_name, loader=None)
        for _attr, _value in _attrs.items():
            setattr(_stub, _attr, _value)
        sys.modules[_name] = _stub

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
    from app.utils.api_token import register_api_token_exception_handler

    test_app = FastAPI()
    register_api_token_exception_handler(test_app)
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service

    with TestClient(test_app, headers=API_KEY_HEADERS) as client:
        yield client

# ---------------------------------------------------------------------------
# Moderação de imagem: serviços mockados e cliente de teste
# ---------------------------------------------------------------------------

#: Ordem canônica das etapas do pipeline das rotas de imagem. A asserção de P4
#: é que a sequência registrada em ``call_log`` é um *prefixo* desta lista.
CANONICAL_ORDER = [
    "validate_image_extension",
    "read_and_validate_size",
    "validate_magic_bytes",
    "classify",
    "save_temp_file",
    "process",
    "remove_temp_file",
]

#: Funções espionadas pela fixture ``call_log``, na ordem em que aparecem no
#: pipeline.
SPIED_FUNCTIONS = (
    "validate_image_extension",
    "read_and_validate_size",
    "validate_magic_bytes",
    "save_temp_file",
    "remove_temp_file",
)

#: Namespaces de router onde as funções acima são espionadas.
SPIED_MODULES = ("app.routes.analysis", "app.routes.vision")


@pytest.fixture
def mock_safety_service() -> MagicMock:
    """
    Mock do SafetyService.

      - is_available: True
      - classify(image_bytes): retorna ("sfw", 0.98)
    """
    service = MagicMock()
    service.is_available = True
    service.classify.return_value = ("sfw", 0.98)
    return service


@pytest.fixture
def mock_ocr_service() -> MagicMock:
    """
    Mock do OcrService.

      - is_available: True
      - extract_text(path): retorna string vazia
    """
    service = MagicMock()
    service.is_available = True
    service.extract_text.return_value = ""
    return service


@pytest.fixture
def mock_vision_service() -> MagicMock:
    """
    Mock do VisionService.

      - is_available: True
      - describe(path): retorna uma descrição não-branca
    """
    service = MagicMock()
    service.is_available = True
    service.describe.return_value = "Uma descrição de teste."
    return service


@pytest.fixture
def moderation_client(
    mock_safety_service: MagicMock,
    mock_ocr_service: MagicMock,
    mock_vision_service: MagicMock,
) -> TestClient:
    """
    TestClient com os routers de análise e de visão montados **sem prefix**,
    e os três serviços de moderação injetados em app.state.

    Os imports dos routers são diferidos para dentro do corpo da fixture: os
    módulos de produção só precisam existir quando um teste efetivamente pede
    esta fixture, e não durante a coleta da suíte inteira.
    """
    from app.routes.analysis import router as analysis_router  # importação diferida
    from app.routes.vision import router as vision_router  # importação diferida

    test_app = FastAPI()
    test_app.include_router(analysis_router)
    test_app.include_router(vision_router)
    test_app.state.safety_service = mock_safety_service
    test_app.state.ocr_service = mock_ocr_service
    test_app.state.vision_service = mock_vision_service

    with TestClient(test_app) as client:
        yield client


@pytest.fixture
def call_log(monkeypatch) -> list[tuple[str, tuple]]:
    """
    Registra, em ordem de invocação, as chamadas às funções do pipeline nos
    namespaces dos dois routers de imagem.

    Cada entrada é uma tupla ``(nome, args)``. Os wrappers delegam à função
    original, preservando o comportamento real (nada é mockado, apenas
    observado). ``read_and_validate_size`` é uma corrotina: o wrapper devolve
    o awaitable produzido pela original, então o chamador segue podendo
    aguardá-lo normalmente.
    """
    log: list[tuple[str, tuple]] = []

    def spy(name, original):
        def wrapper(*args, **kwargs):
            log.append((name, args))
            return original(*args, **kwargs)

        return wrapper

    for module_name in SPIED_MODULES:
        module = importlib.import_module(module_name)  # importação diferida
        for fn_name in SPIED_FUNCTIONS:
            original = getattr(module, fn_name)
            monkeypatch.setattr(module, fn_name, spy(fn_name, original))

    return log
