"""
Testes de integração e smoke para startup e rota de visão.

Cobre:
  - Smoke: aplicação inicia com VisionService mockado (sem carregar o modelo real)
  - VisionService atribuído a app.state.vision_service após lifespan
  - Rota /descreverImagem registrada no app principal
  - Rota /transcreverAudio inalterada após registro do VisionRouter
  - Falha de load_model() no VisionService aborta o startup (RuntimeError)
  - vision_service.py não importa fastapi/starlette

Requirements: 4.1, 4.2, 4.3, 6.1, 6.2, 6.3
"""

import inspect
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI

# ---------------------------------------------------------------------------
# Stub qwen_vl_utils BEFORE any app module is imported
# (the root conftest.py already does this for the test session, but
# explicit guard here makes the file safe if run in isolation)
# ---------------------------------------------------------------------------
if "qwen_vl_utils" not in sys.modules:
    _qwen_stub = types.ModuleType("qwen_vl_utils")
    _qwen_stub.process_vision_info = MagicMock()  # type: ignore[attr-defined]
    sys.modules["qwen_vl_utils"] = _qwen_stub

from app.main import lifespan  # noqa: E402  (import after stub)


# ---------------------------------------------------------------------------
# 1. Smoke: app starts with VisionService mocked
# ---------------------------------------------------------------------------


class TestLifespanSmoke:
    @pytest.mark.asyncio
    async def test_lifespan_runs_without_error_when_models_mocked(self):
        """
        Smoke: o lifespan deve executar até o yield sem levantar qualquer
        exceção quando tanto TranscriptionService.load_model() quanto
        VisionService.load_model() são substituídos por no-ops.
        Requirements: 4.1, 4.2
        """
        test_app = FastAPI()

        mock_ts = MagicMock()
        mock_ts.load_model.return_value = None  # no-op

        mock_ss = MagicMock()
        mock_ss.load_model.return_value = None  # no-op

        mock_ocr = MagicMock()
        mock_ocr.load_model.return_value = None  # no-op

        mock_vs = MagicMock()
        mock_vs.load_model.return_value = None  # no-op

        with patch("app.main.TranscriptionService", return_value=mock_ts), \
             patch("app.main.SafetyService", return_value=mock_ss), \
             patch("app.main.OcrService", return_value=mock_ocr), \
             patch("app.main.VisionService", return_value=mock_vs):
            # Should not raise
            async with lifespan(test_app):
                pass  # lifespan completed → startup was successful


# ---------------------------------------------------------------------------
# 2. VisionService assigned to app.state
# ---------------------------------------------------------------------------


class TestVisionServiceAssignedToState:
    @pytest.mark.asyncio
    async def test_vision_service_set_on_app_state(self):
        """
        Após lifespan com sucesso, app.state.vision_service deve ser a
        instância do VisionService criada durante o startup.
        Requirements: 4.3
        """
        test_app = FastAPI()

        mock_ts = MagicMock()
        mock_ts.load_model.return_value = None

        mock_ss = MagicMock()
        mock_ss.load_model.return_value = None

        mock_ocr = MagicMock()
        mock_ocr.load_model.return_value = None

        mock_vs = MagicMock(spec_set=["load_model", "describe", "is_available"])
        mock_vs.load_model.return_value = None

        with patch("app.main.TranscriptionService", return_value=mock_ts), \
             patch("app.main.SafetyService", return_value=mock_ss), \
             patch("app.main.OcrService", return_value=mock_ocr), \
             patch("app.main.VisionService", return_value=mock_vs):
            async with lifespan(test_app):
                # Inside the lifespan (after startup, before shutdown)
                assert hasattr(test_app.state, "vision_service"), (
                    "app.state.vision_service deve estar definido após startup"
                )
                assert test_app.state.vision_service is mock_vs, (
                    "app.state.vision_service deve ser a instância do VisionService"
                )


# ---------------------------------------------------------------------------
# 3. VisionRouter route registered
# ---------------------------------------------------------------------------


class TestVisionRouterRegistration:
    def test_vision_describe_route_exists(self):
        """
        A rota do VisionRouter deve estar registrada no app principal com o
        path efetivo, sem prefixo ("/descreverImagem", não
        "/vision/descreverImagem").
        Requirements: 6.1, 6.2
        """
        from app.main import app  # importação diferida intencional

        route_paths = [route.path for route in app.routes]
        assert "/descreverImagem" in route_paths, (
            f"Esperava /descreverImagem nas rotas; rotas registradas: {route_paths}"
        )
        prefixed = [path for path in route_paths if path.startswith("/vision")]
        assert not prefixed, (
            "O VisionRouter deve ser incluído sem prefixo; "
            f"rotas prefixadas encontradas: {prefixed}"
        )


# ---------------------------------------------------------------------------
# 4. Transcription router unaffected
# ---------------------------------------------------------------------------


class TestTranscriptionRouterUnaffected:
    def test_transcription_route_still_exists(self):
        """
        O registro do VisionRouter não deve remover nem modificar a rota
        /transcreverAudio existente.
        Requirements: 6.2
        """
        from app.main import app  # importação diferida intencional

        route_paths = [route.path for route in app.routes]
        assert "/transcreverAudio" in route_paths, (
            f"Esperava /transcreverAudio nas rotas; rotas registradas: {route_paths}"
        )


# ---------------------------------------------------------------------------
# 5. VisionService startup failure aborts app
# ---------------------------------------------------------------------------


class TestVisionServiceStartupFailure:
    @pytest.mark.asyncio
    async def test_vision_load_model_failure_reraises(self):
        """
        Se VisionService.load_model() lançar RuntimeError, o lifespan deve
        relançar o erro, abortando a inicialização da aplicação.
        Requirements: 4.2
        """
        test_app = FastAPI()

        mock_ts = MagicMock()
        mock_ts.load_model.return_value = None  # TranscriptionService OK

        mock_ss = MagicMock()
        mock_ss.load_model.return_value = None  # SafetyService OK

        mock_ocr = MagicMock()
        mock_ocr.load_model.return_value = None  # OcrService OK

        mock_vs = MagicMock()
        mock_vs.load_model.side_effect = RuntimeError("model load failed")

        with patch("app.main.TranscriptionService", return_value=mock_ts), \
             patch("app.main.SafetyService", return_value=mock_ss), \
             patch("app.main.OcrService", return_value=mock_ocr), \
             patch("app.main.VisionService", return_value=mock_vs):
            with pytest.raises(RuntimeError, match="model load failed"):
                async with lifespan(test_app):
                    pass  # never reached


# ---------------------------------------------------------------------------
# 6. No FastAPI/Starlette import in vision_service
# ---------------------------------------------------------------------------


class TestVisionServiceHasNoFrameworkImports:
    def test_vision_service_does_not_import_fastapi(self):
        """
        app.services.vision_service não deve importar fastapi nem starlette,
        mantendo o serviço desacoplado do framework HTTP.
        Requirements: 6.3
        """
        import app.services.vision_service as vsmod

        # Gather module-level names that refer to other modules/packages
        forbidden = {"fastapi", "starlette"}

        # Check sys.modules entries loaded by this module via its __spec__ / source
        # Strategy: inspect the source file for import statements
        source_file = inspect.getfile(vsmod)
        with open(source_file, encoding="utf-8") as fh:
            source = fh.read()

        for pkg in forbidden:
            assert pkg not in source, (
                f"app/services/vision_service.py não deve importar '{pkg}', "
                f"mas a palavra foi encontrada no código-fonte."
            )
