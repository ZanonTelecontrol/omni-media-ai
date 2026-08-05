# Feature: image-moderation, Property 22: Qualquer falha de carregamento aborta o startup com log

"""
Property 22: Qualquer falha de carregamento aborta o startup com log

Para qualquer serviço em `{SafetyService, OcrService}` e qualquer subclasse de
`Exception` levantada por seu `load_model()` durante o `lifespan`, o
gerenciador de ciclo de vida propaga a exceção sem chegar ao `yield`, emite um
registro de log de nível `ERROR` e não atribui o atributo correspondente em
`app.state`.

**Validates: Requirements 11.3, 11.4**
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from hypothesis import given, settings
from hypothesis import strategies as st

from app.main import lifespan

#: Serviço que falha (nome da classe em app.main) -> atributo correspondente em app.state
FAILING_SERVICES = {
    "SafetyService": "safety_service",
    "OcrService": "ocr_service",
}

#: Subclasses de Exception usadas para variar o tipo levantado por load_model().
exception_classes = st.sampled_from([RuntimeError, ValueError])


def _make_ok_service() -> MagicMock:
    """Mock de serviço cujo load_model() conclui sem exceção."""
    service = MagicMock()
    service.load_model.return_value = None
    return service


@given(
    failing_service=st.sampled_from(sorted(FAILING_SERVICES)),
    exc_cls=exception_classes,
)
@settings(max_examples=100)
async def test_startup_abort_on_load_failure(failing_service, exc_cls):
    """
    Property 22: Qualquer falha de carregamento aborta o startup com log

    Variando o serviço que falha (SafetyService, OcrService) e a subclasse de
    Exception levantada por load_model(): o lifespan propaga a exceção sem
    alcançar o yield, emite um registro ERROR, e não atribui o atributo
    correspondente em app.state.

    **Validates: Requirements 11.3, 11.4**
    """
    failing_attr = FAILING_SERVICES[failing_service]

    ok_transcription = _make_ok_service()
    ok_vision = _make_ok_service()
    ok_other = _make_ok_service()

    failing_mock = MagicMock()
    failing_mock.load_model.side_effect = exc_cls("falha simulada de carregamento")

    other_service_name = next(
        name for name in FAILING_SERVICES if name != failing_service
    )

    services = {
        "TranscriptionService": MagicMock(return_value=ok_transcription),
        "VisionService": MagicMock(return_value=ok_vision),
        failing_service: MagicMock(return_value=failing_mock),
        other_service_name: MagicMock(return_value=ok_other),
    }

    test_app = FastAPI()

    with patch("app.main.TranscriptionService", services["TranscriptionService"]), patch(
        "app.main.VisionService", services["VisionService"]
    ), patch("app.main.SafetyService", services["SafetyService"]), patch(
        "app.main.OcrService", services["OcrService"]
    ):
        with caplog_context() as caplog:
            with pytest.raises(exc_cls):
                async with lifespan(test_app):
                    pytest.fail(
                        f"lifespan alcançou o yield apesar da falha em {failing_service}"
                    )

        assert not hasattr(test_app.state, failing_attr), (
            f"app.state.{failing_attr} não deveria ser atribuído após falha em "
            f"{failing_service}.load_model()"
        )

        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records, (
            f"Nenhum registro de log ERROR foi emitido após falha em "
            f"{failing_service}.load_model()"
        )


class caplog_context:
    """Context manager mínimo para capturar logs sem depender da fixture caplog
    do pytest dentro de um teste parametrizado por Hypothesis (que não injeta
    fixtures a cada exemplo gerado)."""

    def __enter__(self):
        self._handler = _ListHandler()
        self._logger = logging.getLogger("app.main")
        self._previous_level = self._logger.level
        self._logger.addHandler(self._handler)
        self._logger.setLevel(logging.DEBUG)
        return self._handler

    def __exit__(self, exc_type, exc, tb):
        self._logger.removeHandler(self._handler)
        self._logger.setLevel(self._previous_level)
        return False


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)
