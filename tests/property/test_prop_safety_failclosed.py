# Feature: image-moderation
#
# Este arquivo é compartilhado por duas propriedades:
#   - Property 1 (esta tarefa, 16.1): invariante positivo de `sensivel: false`
#   - Property 2 (tarefa 16.2, adicionada depois): fail-closed de toda falha
#
# Cada propriedade vive em sua própria seção, claramente delimitada por um
# cabeçalho `# === ... ===`, para que a tarefa 16.2 possa apenas anexar sua
# seção ao final do arquivo sem tocar no que já existe aqui.

"""
Property 1: `"sensivel": false` implica Gate concluído com sucesso e SFW

Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem} e
qualquer resultado do Gate de Segurança — classificação SFW, classificação
sensível, exceção de qualquer tipo, `is_available` igual a `False`, estouro
do tempo limite, saturação do pool de admissão ou retorno malformado — se o
corpo da resposta contém a chave `sensivel` com valor `false`, então
`classify()` retornou a categoria `"sfw"` com Score em `[0.0, 1.0]`, sem
exceção e dentro do tempo limite. Em todos os demais resultados do Gate,
nenhum corpo de resposta contém `"sensivel": false`.

Validates: Requirements 1.10, 2.11, 4.4
"""

import asyncio
import time
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.utils.safety_gate as gate_module
from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router

# ---------------------------------------------------------------------------
# === Property 1: sensivel:false <=> Gate concluído com sucesso e SFW =====
# ---------------------------------------------------------------------------

# Bytes JPEG mínimos válidos (magic bytes JPEG + payload arbitrário curto),
# reaproveitados do padrão já usado em test_prop_response_analysis.py.
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

ROUTES = ("/extrairTextoImagem", "/descreverImagem")

# Valores originais, capturados uma única vez no import do módulo, para que
# cada exemplo do Hypothesis possa restaurar o estado do gate antes de
# aplicar (ou não) seu próprio override — sem isso, um override de um
# exemplo de "saturação" (ou "timeout") vazaria para o próximo exemplo, que
# poderia não esperar por ele.
_ORIGINAL_GET_SLOTS = gate_module._get_slots
_ORIGINAL_ADMISSION_BUDGET_MS = gate_module.ADMISSION_BUDGET_MS
_ORIGINAL_GET_SAFETY_TIMEOUT_MS = gate_module.get_safety_timeout_ms

_score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_nan_or_out_of_range_score = st.floats(allow_nan=True).filter(
    lambda f: f != f or not 0.0 <= f <= 1.0  # `f != f` é o teste de NaN
)
_unknown_category = st.text().filter(lambda s: s not in {"sfw", "nsfw", "nsfl"})

# --- estratégia de resultado do Gate: um de sete "tipos" de desfecho -------
_sfw_outcome = st.tuples(st.just("sfw"), _score).map(
    lambda t: ("sfw", (t[0], t[1]))
)
_sensitive_outcome = st.tuples(st.sampled_from(["nsfw", "nsfl"]), _score).map(
    lambda t: ("sensitive", (t[0], t[1]))
)
_exception_outcome = st.sampled_from(
    [ValueError, RuntimeError, OSError, KeyError, MemoryError]
).map(lambda cls: ("exception", cls))
_unavailable_outcome = st.just(("unavailable", None))
_timeout_outcome = st.just(("timeout", None))
_saturation_outcome = st.just(("saturation", None))
_malformed_outcome = st.one_of(
    st.none(),
    st.tuples(_unknown_category, _score),
    st.tuples(st.sampled_from(["sfw", "nsfw", "nsfl"]), _nan_or_out_of_range_score),
    st.tuples(st.just("sfw")),  # aridade 1
    st.tuples(st.just("sfw"), _score, _score),  # aridade 3
).map(lambda r: ("malformed", r))

gate_outcome = st.one_of(
    _sfw_outcome,
    _sensitive_outcome,
    _exception_outcome,
    _unavailable_outcome,
    _timeout_outcome,
    _saturation_outcome,
    _malformed_outcome,
)


def _make_app(safety_service: MagicMock) -> FastAPI:
    """
    Monta uma app FastAPI com os dois routers de imagem, sem `prefix`, e os
    três serviços injetados em `app.state`. `ocr_service` e `vision_service`
    são mocks permissivos: nenhum dos dois deveria ser exercitado nos ramos
    não-SFW, e no ramo SFW eles nunca falham, isolando a propriedade do
    comportamento pós-gate.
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


@given(route=st.sampled_from(ROUTES), outcome=gate_outcome)
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_sensivel_false_implies_gate_sfw(monkeypatch, route, outcome):
    """
    Property 1: `"sensivel": false` implica Gate concluído com sucesso e SFW

    Validates: Requirements 1.10, 2.11, 4.4
    """
    kind, payload = outcome

    # Restaura o estado do gate a cada exemplo, antes de aplicar o override
    # específico deste `kind` (ver comentário de `_ORIGINAL_*` acima).
    monkeypatch.setattr(gate_module, "_get_slots", _ORIGINAL_GET_SLOTS)
    monkeypatch.setattr(
        gate_module, "ADMISSION_BUDGET_MS", _ORIGINAL_ADMISSION_BUDGET_MS
    )
    monkeypatch.setattr(
        gate_module, "get_safety_timeout_ms", _ORIGINAL_GET_SAFETY_TIMEOUT_MS
    )

    safety_service = MagicMock()
    safety_service.is_available = True

    if kind in ("sfw", "sensitive"):
        category, score = payload
        safety_service.classify.return_value = (category, score)
    elif kind == "exception":
        safety_service.classify.side_effect = payload
    elif kind == "unavailable":
        safety_service.is_available = False
    elif kind == "timeout":
        # Prazo minúsculo + `classify()` mais lento que o prazo: o worker
        # nunca termina a tempo. Valores pequenos o suficiente para manter o
        # teste rápido em 100 exemplos.
        monkeypatch.setattr(gate_module, "get_safety_timeout_ms", lambda: 20)

        def _slow_classify(_image_bytes):
            time.sleep(0.05)
            return "sfw", 0.1

        safety_service.classify.side_effect = _slow_classify
    elif kind == "saturation":
        # Semáforo sem nenhuma vaga: `acquire()` nunca é liberado dentro do
        # orçamento de admissão (reduzido para o teste ser rápido).
        monkeypatch.setattr(gate_module, "ADMISSION_BUDGET_MS", 10)
        monkeypatch.setattr(
            gate_module, "_get_slots", lambda: asyncio.Semaphore(0)
        )
    elif kind == "malformed":
        safety_service.classify.return_value = payload
    else:  # pragma: no cover - defensivo, todo `kind` é tratado acima
        raise AssertionError(f"kind inesperado: {kind}")

    app = _make_app(safety_service)

    with TestClient(app) as client:
        response = client.post(
            route,
            files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
        )

    body = response.json()
    sensivel_false = body.get("sensivel") is False

    if sensivel_false:
        # Direção 1: `sensivel: false` no corpo ⟹ `classify()` retornou
        # `"sfw"` com Score em [0.0, 1.0], sem exceção e dentro do prazo.
        assert kind == "sfw", (
            f"corpo com sensivel:false para um resultado de gate que não é "
            f"SFW: kind={kind!r}, rota={route!r}, body={body!r}"
        )
        assert response.status_code == 200

        category, score = payload
        assert category == "sfw"
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
    else:
        # Direção 2 (contrapositiva): todo resultado SFW do gate — com os
        # colaboradores pós-gate permissivos desta fixture — produz
        # `sensivel: false`. Nenhum outro `kind` deveria produzir esse corpo,
        # o que já foi verificado no ramo acima; aqui garantimos que SFW não
        # "escapa" sem produzir o corpo esperado.
        assert kind != "sfw", (
            f"resultado de gate SFW não produziu sensivel:false: "
            f"rota={route!r}, body={body!r}"
        )


# ---------------------------------------------------------------------------
# === Property 2: Toda falha do Gate produz 503 fail-closed ================
# ---------------------------------------------------------------------------

"""
Property 2: Toda falha do Gate produz exatamente uma resposta 503 fail-closed

Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem} e
qualquer modo de falha do Gate de Segurança — exceção arbitrária (incluindo
`MemoryError`), serviço indisponível, timeout, saturação do pool de admissão
ou retorno malformado de `classify()` (categoria fora do conjunto válido,
Score fora de `[0,1]`, `NaN`, `None` ou aridade 1 e 3) — a resposta é sempre
503, com o conjunto de chaves exatamente `{success, sensivel, error}`,
`sensivel` igual a `True` e `error` igual a `MSG_SAFETY_UNVERIFIED`. Os
status 200, 400, 500 e 507 nunca ocorrem para esses modos de falha.

Validates: Requirements 1.11, 2.10, 4.1, 4.2, 4.5, 4.7, 4.8, 4.9
"""

from app.utils.error_handlers import MSG_SAFETY_UNVERIFIED  # noqa: E402

# Restrita às cinco variantes de `gate_outcome` que produzem FAILED no gate
# — exclui deliberadamente `_sfw_outcome` e `_sensitive_outcome`, já que a
# Property 2 é especificamente sobre FALHA do gate, não sucesso nem
# classificação sensível.
gate_failure_outcome = st.one_of(
    _exception_outcome,
    _unavailable_outcome,
    _timeout_outcome,
    _saturation_outcome,
    _malformed_outcome,
)


def _configure_gate_failure(monkeypatch, safety_service, kind, payload):
    """
    Configura `safety_service` (e, quando necessário, o estado do módulo do
    gate) para produzir o modo de falha `kind`.

    Replica, para os mesmos `kind`s, exatamente a mesma lógica de branching
    usada por `test_sensivel_false_implies_gate_sfw` (Property 1) — mantida
    como função própria desta seção, sem alterar aquele teste.
    """
    if kind == "exception":
        safety_service.classify.side_effect = payload
    elif kind == "unavailable":
        safety_service.is_available = False
    elif kind == "timeout":
        # Prazo minúsculo + `classify()` mais lento que o prazo: o worker
        # nunca termina a tempo. Valores pequenos o suficiente para manter o
        # teste rápido em 100 exemplos.
        monkeypatch.setattr(gate_module, "get_safety_timeout_ms", lambda: 20)

        def _slow_classify(_image_bytes):
            time.sleep(0.05)
            return "sfw", 0.1

        safety_service.classify.side_effect = _slow_classify
    elif kind == "saturation":
        # Semáforo sem nenhuma vaga: `acquire()` nunca é liberado dentro do
        # orçamento de admissão (reduzido para o teste ser rápido).
        monkeypatch.setattr(gate_module, "ADMISSION_BUDGET_MS", 10)
        monkeypatch.setattr(
            gate_module, "_get_slots", lambda: asyncio.Semaphore(0)
        )
    elif kind == "malformed":
        safety_service.classify.return_value = payload
    else:  # pragma: no cover - defensivo, todo `kind` de gate_failure_outcome é tratado acima
        raise AssertionError(f"kind inesperado: {kind}")


@given(route=st.sampled_from(ROUTES), outcome=gate_failure_outcome)
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_gate_failure_always_503_failclosed(monkeypatch, route, outcome):
    """
    Property 2: Toda falha do Gate produz exatamente uma resposta 503
    fail-closed

    Validates: Requirements 1.11, 2.10, 4.1, 4.2, 4.5, 4.7, 4.8, 4.9
    """
    kind, payload = outcome

    # Restaura o estado do gate a cada exemplo, antes de aplicar o override
    # específico deste `kind` (mesmo padrão da Property 1, para que um
    # override de "saturação" ou "timeout" não vaze entre exemplos).
    monkeypatch.setattr(gate_module, "_get_slots", _ORIGINAL_GET_SLOTS)
    monkeypatch.setattr(
        gate_module, "ADMISSION_BUDGET_MS", _ORIGINAL_ADMISSION_BUDGET_MS
    )
    monkeypatch.setattr(
        gate_module, "get_safety_timeout_ms", _ORIGINAL_GET_SAFETY_TIMEOUT_MS
    )

    safety_service = MagicMock()
    safety_service.is_available = True

    _configure_gate_failure(monkeypatch, safety_service, kind, payload)

    app = _make_app(safety_service)

    with TestClient(app) as client:
        response = client.post(
            route,
            files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
        )

    body = response.json()

    assert response.status_code == 503, (
        f"kind={kind!r} rota={route!r} não produziu 503: "
        f"status={response.status_code!r}, body={body!r}"
    )
    assert response.status_code not in (200, 400, 500, 507)
    assert set(body.keys()) == {"success", "sensivel", "error"}
    assert body["sensivel"] is True
    assert body["error"] == MSG_SAFETY_UNVERIFIED
