"""
Testes unitários para app/main.py

Cobre:
  - _ensure_uploads_dir: cria o diretório quando não existe; não falha quando já existe
  - lifespan: falha em load_model loga o erro e interrompe a inicialização (RuntimeError relançado)

Requirements: 4.3, 4.4
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI

from app.main import _ensure_uploads_dir, lifespan


@pytest.fixture(autouse=True)
def mock_services_not_relevant_to_each_test():
    """Evita carregar modelos reais que não são alvo dos testes de lifecycle."""
    with patch("app.main.ClassificationService", return_value=MagicMock()), \
         patch("app.main.TextService", return_value=MagicMock()):
        yield


# ---------------------------------------------------------------------------
# _ensure_uploads_dir
# ---------------------------------------------------------------------------


class TestEnsureUploadsDir:
    def test_ensure_uploads_dir_creates_directory(self, tmp_path: Path):
        """Se uploads/ não existe, deve ser criado."""
        target = tmp_path / "uploads"
        assert not target.exists()

        # Patching Path so "uploads" resolves inside tmp_path
        with patch("app.main.Path", side_effect=lambda *args: tmp_path / args[0] if args else Path()):
            _ensure_uploads_dir()

        assert target.exists()
        assert target.is_dir()

    def test_ensure_uploads_dir_when_already_exists(self, tmp_path: Path):
        """Se uploads/ já existe, não deve levantar exceção (exists_ok=True)."""
        target = tmp_path / "uploads"
        target.mkdir()
        assert target.exists()

        with patch("app.main.Path", side_effect=lambda *args: tmp_path / args[0] if args else Path()):
            # Não deve levantar FileExistsError nem qualquer outra exceção
            _ensure_uploads_dir()

        assert target.exists()
        assert target.is_dir()


# ---------------------------------------------------------------------------
# lifespan — falha em load_model
# ---------------------------------------------------------------------------


class TestLifespanLoadModelFailure:
    @pytest.mark.asyncio
    async def test_lifespan_load_model_failure_raises(self):
        """Quando load_model levanta RuntimeError, o lifespan deve relançar a exceção."""
        test_app = FastAPI()
        mock_service = MagicMock()
        mock_service.load_model.side_effect = RuntimeError("model load failed")
        mock_vision_service = MagicMock()
        mock_safety_service = MagicMock()
        mock_ocr_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_service), \
             patch("app.main.SafetyService", return_value=mock_safety_service), \
             patch("app.main.OcrService", return_value=mock_ocr_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            with pytest.raises(RuntimeError, match="model load failed"):
                async with lifespan(test_app):
                    pass  # nunca deve chegar aqui

    @pytest.mark.asyncio
    async def test_lifespan_load_model_failure_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ):
        """Quando load_model falha, a exceção deve ser registrada no log antes de relançar."""
        test_app = FastAPI()
        mock_service = MagicMock()
        mock_service.load_model.side_effect = RuntimeError("falha crítica do modelo")
        mock_vision_service = MagicMock()
        mock_safety_service = MagicMock()
        mock_ocr_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_service), \
             patch("app.main.SafetyService", return_value=mock_safety_service), \
             patch("app.main.OcrService", return_value=mock_ocr_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            with caplog.at_level(logging.ERROR, logger="app.main"):
                with pytest.raises(RuntimeError):
                    async with lifespan(test_app):
                        pass

        assert any(
            "Falha crítica" in record.message or "modelo" in record.message.lower()
            for record in caplog.records
        )


# ---------------------------------------------------------------------------
# lifespan — SafetyService e OcrService: sucesso e falha
# ---------------------------------------------------------------------------


class TestLifespanLoadsSafetyAndOcrServices:
    @pytest.mark.asyncio
    async def test_lifespan_success_assigns_services_to_state(self):
        """Após um lifespan bem-sucedido, app.state.safety_service e app.state.ocr_service
        devem apontar para as instâncias mockadas."""
        test_app = FastAPI()
        mock_transcription_service = MagicMock()
        mock_safety_service = MagicMock()
        mock_ocr_service = MagicMock()
        mock_document_analysis_service = MagicMock()
        mock_vision_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_transcription_service), \
             patch("app.main.SafetyService", return_value=mock_safety_service), \
             patch("app.main.OcrService", return_value=mock_ocr_service), \
             patch("app.main.DocumentAnalysisService", return_value=mock_document_analysis_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            async with lifespan(test_app):
                assert test_app.state.safety_service is mock_safety_service
                assert test_app.state.ocr_service is mock_ocr_service
                assert test_app.state.document_analysis_service is mock_document_analysis_service

    @pytest.mark.asyncio
    async def test_lifespan_safety_service_failure_aborts_before_state_assignment(self):
        """Quando SafetyService.load_model() falha, a exceção deve se propagar e
        app.state.safety_service não deve ser atribuído. TranscriptionService deve
        ter sido carregado com sucesso antes da falha."""
        test_app = FastAPI()
        mock_transcription_service = MagicMock()
        mock_safety_service = MagicMock()
        mock_safety_service.load_model.side_effect = RuntimeError("safety model load failed")
        mock_ocr_service = MagicMock()
        mock_vision_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_transcription_service), \
             patch("app.main.SafetyService", return_value=mock_safety_service), \
             patch("app.main.OcrService", return_value=mock_ocr_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            with pytest.raises(RuntimeError, match="safety model load failed"):
                async with lifespan(test_app):
                    pass  # nunca deve chegar aqui

        mock_transcription_service.load_model.assert_called_once()
        assert test_app.state.transcription_service is mock_transcription_service
        assert not hasattr(test_app.state, "safety_service")

    @pytest.mark.asyncio
    async def test_lifespan_ocr_service_failure_aborts_before_state_assignment(self):
        """Quando OcrService.load_model() falha, a exceção deve se propagar e
        app.state.ocr_service não deve ser atribuído. SafetyService deve ter sido
        carregado com sucesso antes da falha."""
        test_app = FastAPI()
        mock_transcription_service = MagicMock()
        mock_safety_service = MagicMock()
        mock_ocr_service = MagicMock()
        mock_ocr_service.load_model.side_effect = RuntimeError("ocr model load failed")
        mock_vision_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_transcription_service), \
             patch("app.main.SafetyService", return_value=mock_safety_service), \
             patch("app.main.OcrService", return_value=mock_ocr_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            with pytest.raises(RuntimeError, match="ocr model load failed"):
                async with lifespan(test_app):
                    pass  # nunca deve chegar aqui

        mock_safety_service.load_model.assert_called_once()
        assert test_app.state.safety_service is mock_safety_service
        assert not hasattr(test_app.state, "ocr_service")


# ---------------------------------------------------------------------------
# lifespan — perfil local_audio (só transcrição)
# ---------------------------------------------------------------------------


class TestLifespanLocalAudioProfile:
    @pytest.mark.asyncio
    async def test_lifespan_carrega_apenas_transcricao(self, monkeypatch, tmp_path: Path):
        """Com só 'transcription' habilitado, Safety/OCR/Vision não são instanciados."""
        import app.main as main_module

        monkeypatch.setattr(main_module, "ENABLED_SERVICE_NAMES", frozenset({"transcription"}))
        monkeypatch.setattr(
            main_module,
            "_SERVICE_DEFINITIONS",
            [("transcription", "transcription_service", "TranscriptionService", "modelo de transcrição")],
        )
        monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))

        test_app = FastAPI()
        mock_transcription_service = MagicMock()

        with patch("app.main.TranscriptionService", return_value=mock_transcription_service), \
             patch("app.main.SafetyService") as safety_cls, \
             patch("app.main.OcrService") as ocr_cls, \
             patch("app.main.VisionService") as vision_cls:
            async with lifespan(test_app):
                assert test_app.state.transcription_service is mock_transcription_service
                assert getattr(test_app.state, "safety_service", None) is None
                assert getattr(test_app.state, "ocr_service", None) is None
                assert test_app.state.enabled_service_names == frozenset({"transcription"})

        mock_transcription_service.load_model.assert_called_once()
        safety_cls.assert_not_called()
        ocr_cls.assert_not_called()
        vision_cls.assert_not_called()


# ---------------------------------------------------------------------------
# rotas registradas
# ---------------------------------------------------------------------------


class TestRegisteredRoutes:
    def test_all_expected_routes_are_registered(self):
        """As três rotas principais devem estar registradas na app."""
        from app.main import app as main_app

        paths = [r.path for r in main_app.routes]
        assert "/transcreverAudio" in paths
        assert "/extrairTextoImagem" in paths
        assert "/analisarDocumento" in paths
        assert "/descreverImagem" in paths
