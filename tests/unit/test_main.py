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

        with patch("app.main.TranscriptionService", return_value=mock_service), \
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

        with patch("app.main.TranscriptionService", return_value=mock_service), \
             patch("app.main.VisionService", return_value=mock_vision_service):
            with caplog.at_level(logging.ERROR, logger="app.main"):
                with pytest.raises(RuntimeError):
                    async with lifespan(test_app):
                        pass

        assert any(
            "Falha crítica" in record.message or "modelo" in record.message.lower()
            for record in caplog.records
        )
