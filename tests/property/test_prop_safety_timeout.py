# Feature: image-moderation

"""
Property 5: A resposta de timeout respeita o limite de `SAFETY_TIMEOUT_MS + 500 ms`

Para qualquer `SAFETY_TIMEOUT_MS` em `[50, 300]` e qualquer rota em
{POST /extrairTextoImagem, POST /descreverImagem}, se `classify()` demora mais
que o tempo limite configurado, a resposta é 503 e o tempo de parede
observado em torno da chamada HTTP não excede `SAFETY_TIMEOUT_MS + 500 ms`.
O corpo da resposta é sempre o corpo fail-closed padrão — nenhum resultado
tardio de `classify()` chega a influenciá-lo, porque a resposta já foi
enviada quando (e se) `classify()` retornar.

Validates: Requirements 4.3
"""

import time
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.utils.safety_gate as gate_module
from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router
from app.utils.error_handlers import MSG_SAFETY_UNVERIFIED

VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

ROUTES = ("/extrairTextoImagem", "/descreverImagem")

# Capturado uma única vez no import do módulo para restaurar o estado do gate
# antes de cada exemplo (mesmo padrão de test_prop_safety_failclosed.py).
_ORIGINAL_GET_SAFETY_TIMEOUT_MS = gate_module.get_safety_timeout_ms


def _make_app(safety_service: MagicMock) -> FastAPI:
    """
    Monta uma app FastAPI com os dois routers de imagem, sem `prefix`, e os
    três serviços injetados em `app.state`. `ocr_service` e `vision_service`
    são mocks permissivos — nenhum dos dois deveria ser exercitado, já que o
    gate falha por timeout antes de qualquer processamento pós-gate.
    """
    app = FastAPI()
    app.include_router(analysis_router)
    app.include_router(vision_router)
    app.state.safety_service = safety_service

    ocr_service = MagicMock()
    ocr_service.is_available = True
    ocr_service.extract_text.return_value = ""
    app.state.ocr_service = ocr_service

    vision_service = MagicMock()
    vision_service.is_available = True
    vision_service.describe.return_value = "uma descricao"
    app.state.vision_service = vision_service

    return app


@given(
    timeout_ms=st.integers(min_value=50, max_value=300),
    route=st.sampled_from(ROUTES),
)
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_timeout_response_respects_time_budget(monkeypatch, timeout_ms, route):
    """
    Property 5: A resposta de timeout respeita o limite de
    `SAFETY_TIMEOUT_MS + 500 ms`

    Validates: Requirements 4.3
    """
    # Restaura o estado do gate antes de aplicar o override deste exemplo.
    monkeypatch.setattr(gate_module, "get_safety_timeout_ms", _ORIGINAL_GET_SAFETY_TIMEOUT_MS)
    monkeypatch.setattr(gate_module, "get_safety_timeout_ms", lambda: timeout_ms)

    # Duração estritamente maior que o limite, com margem confortável sem
    # deixar o teste lento: o worker nunca chega a devolver o resultado a
    # tempo do `wait_for` no gate.
    duration_s = (timeout_ms / 1000) + 0.15

    def _slow_classify(_image_bytes):
        time.sleep(duration_s)
        return "sfw", 0.1

    safety_service = MagicMock()
    safety_service.is_available = True
    safety_service.classify.side_effect = _slow_classify

    app = _make_app(safety_service)

    with TestClient(app) as client:
        start = time.monotonic()
        response = client.post(
            route,
            files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
        )
        elapsed_ms = (time.monotonic() - start) * 1000

    assert response.status_code == 503
    assert elapsed_ms <= timeout_ms + 500, (
        f"tempo de resposta excedeu o orçamento: elapsed_ms={elapsed_ms:.1f} "
        f"timeout_ms={timeout_ms} rota={route!r}"
    )

    # O corpo é exatamente o corpo fail-closed padrão: o resultado tardio (ou
    # nunca-chegado) de `classify()` não influencia a resposta, porque ela já
    # foi enviada antes de `classify()` retornar.
    assert response.json() == {
        "success": False,
        "sensivel": True,
        "error": MSG_SAFETY_UNVERIFIED,
    }
