"""
Testes unitários para app/utils/safety_gate.py

Cobre `run_safety_gate()`:
  - Cada modo de falha isolado, com asserção sobre `GateResult.reason`:
    "indisponivel", "saturado", "timeout", "excecao", "malformado"
    (R4.1, R4.2, R4.7)
  - Os dois primeiros ("indisponivel", "saturado") nunca invocam `classify()`
  - Os caminhos de sucesso `SFW` e `SENSITIVE`

`run_safety_gate()` é assíncrona: os testes usam `pytest.mark.asyncio`
(`asyncio_mode = auto` já habilitado em pytest.ini, como em
tests/unit/test_main.py). Nenhum modelo real é carregado — `safety_service`
é sempre um `MagicMock`.

Requirements: 4.1, 4.2, 4.7
"""

import asyncio
from unittest.mock import MagicMock

import pytest

from app.utils import safety_gate as gate_module
from app.utils.safety_gate import GateStatus, run_safety_gate

IMAGE_BYTES = b"fake-image-bytes"

_PATCH_TIMEOUT_MS = "app.utils.safety_gate.get_safety_timeout_ms"


def _mock_service(
    is_available: bool = True,
    classify_return=("sfw", 0.1),
    classify_side_effect=None,
) -> MagicMock:
    """Devolve um `safety_service` mockado com só `is_available`/`classify`."""
    service = MagicMock()
    service.is_available = is_available
    if classify_side_effect is not None:
        service.classify.side_effect = classify_side_effect
    else:
        service.classify.return_value = classify_return
    return service


# ---------------------------------------------------------------------------
# R4.2 — is_available falso: FAILED("indisponivel") sem chamar classify()
# ---------------------------------------------------------------------------


class TestUnavailableService:
    @pytest.mark.asyncio
    async def test_reason_is_indisponivel(self):
        service = _mock_service(is_available=False)

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.FAILED
        assert result.reason == "indisponivel"

    @pytest.mark.asyncio
    async def test_classify_is_never_called(self):
        service = _mock_service(is_available=False)

        await run_safety_gate(service, IMAGE_BYTES)

        service.classify.assert_not_called()


# ---------------------------------------------------------------------------
# R4.1 — sem vaga no semáforo em ADMISSION_BUDGET_MS: FAILED("saturado"),
# também sem chamar classify()
# ---------------------------------------------------------------------------


class TestSaturated:
    """
    Um semáforo com zero permissões nunca libera `acquire()`: dentro do
    orçamento de admissão (reduzido para o teste ser rápido), `wait_for`
    sempre levanta `TimeoutError` e o gate responde "saturado" antes de
    tocar em `classify()`.
    """

    @pytest.fixture(autouse=True)
    def _force_no_slot(self, monkeypatch):
        monkeypatch.setattr(gate_module, "ADMISSION_BUDGET_MS", 20)
        monkeypatch.setattr(
            gate_module, "_get_slots", lambda: asyncio.Semaphore(0)
        )

    @pytest.mark.asyncio
    async def test_reason_is_saturado(self):
        service = _mock_service()

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.FAILED
        assert result.reason == "saturado"

    @pytest.mark.asyncio
    async def test_classify_is_never_called(self):
        service = _mock_service()

        await run_safety_gate(service, IMAGE_BYTES)

        service.classify.assert_not_called()


# ---------------------------------------------------------------------------
# R4.7 (etapa 3) — classify() além do prazo: FAILED("timeout")
# ---------------------------------------------------------------------------


class TestTimeout:
    """
    `SAFETY_TIMEOUT_MS` é reduzido para o teste ser rápido, e `classify()`
    dorme por mais tempo do que esse prazo — `asyncio.wait_for` desiste antes
    de a thread do executor terminar.
    """

    @pytest.fixture(autouse=True)
    def _short_timeout(self, monkeypatch):
        monkeypatch.setattr(gate_module, "get_safety_timeout_ms", lambda: 50)

    @pytest.mark.asyncio
    async def test_reason_is_timeout(self):
        import time

        def _slow_classify(_image_bytes):
            time.sleep(0.3)
            return "sfw", 0.1

        service = _mock_service(classify_side_effect=_slow_classify)

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.FAILED
        assert result.reason == "timeout"


# ---------------------------------------------------------------------------
# R4.7 (etapa 3) — exceção de classify(): FAILED("excecao")
# ---------------------------------------------------------------------------


class TestException:
    @pytest.mark.asyncio
    async def test_reason_is_excecao(self):
        service = _mock_service(classify_side_effect=RuntimeError("boom"))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.FAILED
        assert result.reason == "excecao"


# ---------------------------------------------------------------------------
# R4.7 (etapa 4) — contrato de retorno inválido: FAILED("malformado")
# ---------------------------------------------------------------------------


class TestMalformed:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "malformed_result",
        [
            None,
            "sfw",
            ("sfw",),
            ("sfw", 0.5, "extra"),
            ("desconhecida", 0.5),
            ("sfw", 1),
            ("sfw", "0.5"),
            ("sfw", float("nan")),
            ("sfw", -0.01),
            ("sfw", 1.01),
        ],
        ids=[
            "none",
            "not-a-tuple",
            "arity-1",
            "arity-3",
            "unknown-category",
            "score-int-not-float",
            "score-str-not-float",
            "score-nan",
            "score-below-zero",
            "score-above-one",
        ],
    )
    async def test_reason_is_malformado(self, malformed_result):
        service = _mock_service(classify_return=malformed_result)

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.FAILED
        assert result.reason == "malformado"


# ---------------------------------------------------------------------------
# R4.7 (etapa 5) — categoria "sfw": GateResult(SFW, category, score)
# ---------------------------------------------------------------------------


class TestSfwPath:
    @pytest.mark.asyncio
    async def test_status_is_sfw(self):
        service = _mock_service(classify_return=("sfw", 0.12))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.SFW

    @pytest.mark.asyncio
    async def test_category_and_score_are_preserved(self):
        service = _mock_service(classify_return=("sfw", 0.12))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.category == "sfw"
        assert result.score == 0.12

    @pytest.mark.asyncio
    async def test_reason_is_none_on_success(self):
        service = _mock_service(classify_return=("sfw", 0.12))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.reason is None


# ---------------------------------------------------------------------------
# R4.7 (etapa 5) — categoria sensível: GateResult(SENSITIVE, category, score)
# ---------------------------------------------------------------------------


class TestSensitivePath:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("category,score", [("nsfw", 0.87), ("nsfl", 0.99)])
    async def test_status_is_sensitive(self, category, score):
        service = _mock_service(classify_return=(category, score))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.status == GateStatus.SENSITIVE

    @pytest.mark.asyncio
    @pytest.mark.parametrize("category,score", [("nsfw", 0.87), ("nsfl", 0.99)])
    async def test_category_and_score_are_preserved(self, category, score):
        service = _mock_service(classify_return=(category, score))

        result = await run_safety_gate(service, IMAGE_BYTES)

        assert result.category == category
        assert result.score == score
