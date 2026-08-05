"""
Testes de integração para o módulo de moderação de imagem.

Cobre:
  - POST /descreverImagem funciona sem chamada prévia a /extrairTextoImagem
  - POST /transcreverImagem responde 404 (rota renomeada para /descreverImagem)
  - analysis_router e vision_router estão ambos registrados em app.main.app

Requirements: 8.9, 10.4, 11.8, 11.9, 12.1, 12.2, 12.3, 12.5, 12.6
"""

import sys
import types
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Stub qwen_vl_utils BEFORE any app module is imported (mesmo padrão usado em
# test_vision_integration.py) para manter este arquivo seguro se executado
# isoladamente.
# ---------------------------------------------------------------------------
if "qwen_vl_utils" not in sys.modules:
    _qwen_stub = types.ModuleType("qwen_vl_utils")
    _qwen_stub.process_vision_info = MagicMock()  # type: ignore[attr-defined]
    sys.modules["qwen_vl_utils"] = _qwen_stub

from app.routes.vision import router as vision_router  # noqa: E402

VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16


def _make_vision_only_app() -> FastAPI:
    """
    Monta uma app FastAPI isolada com apenas o vision_router e serviços
    mockados em app.state — sem o lifespan de app.main, para não disparar o
    carregamento real dos modelos (TranscriptionService/SafetyService/
    OcrService/VisionService fariam chamadas de rede/carregamento pesado).
    """
    isolated_app = FastAPI()
    isolated_app.include_router(vision_router)

    mock_safety = MagicMock()
    mock_safety.is_available = True
    mock_safety.classify.return_value = ("sfw", 0.1)
    isolated_app.state.safety_service = mock_safety

    mock_vision = MagicMock()
    mock_vision.describe.return_value = "uma descrição qualquer"
    isolated_app.state.vision_service = mock_vision

    return isolated_app


class TestDescreverImagemWithoutPriorAnalise:
    def test_descrever_imagem_works_without_prior_analisar_imagem_call(self):
        """
        /descreverImagem deve funcionar de forma independente, sem exigir
        nenhuma chamada anterior a /extrairTextoImagem (os dois endpoints são
        stateless e não compartilham estado entre requisições).
        Requirements: 12.1, 12.2
        """
        isolated_app = _make_vision_only_app()

        with patch("app.routes.vision.save_temp_file") as mock_save, \
             patch("app.routes.vision.remove_temp_file"):
            mock_save.return_value = MagicMock()

            with TestClient(isolated_app) as client:
                response = client.post(
                    "/descreverImagem",
                    files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
                )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["sensivel"] is False
        assert body["descricao"] == "uma descrição qualquer"


class TestOldTranscreverImagemRouteRemoved:
    def test_post_transcrever_imagem_returns_404(self):
        """
        POST /transcreverImagem (path antigo, antes do rename da tarefa 14.1)
        não deve mais existir: a requisição a uma app contendo apenas o
        vision_router deve responder 404.
        Requirements: 11.8, 11.9
        """
        isolated_app = _make_vision_only_app()

        with TestClient(isolated_app) as client:
            response = client.post(
                "/transcreverImagem",
                files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
            )

        assert response.status_code == 404

    def test_post_transcrever_imagem_returns_404_on_real_app(self):
        """
        Mesma verificação, mas contra a app real (app.main.app) — o lifespan
        completo é exercitado com os quatro serviços mockados (Transcription/
        Safety/Ocr/Vision) para evitar carregamento real de modelos, e então
        confirma-se que /transcreverImagem não está registrado (404) mesmo
        com a app real totalmente montada.
        Requirements: 11.8, 11.9
        """
        mock_ts = MagicMock()
        mock_ts.load_model.return_value = None

        mock_ss = MagicMock()
        mock_ss.load_model.return_value = None

        mock_ocr = MagicMock()
        mock_ocr.load_model.return_value = None

        mock_vs = MagicMock()
        mock_vs.load_model.return_value = None

        with patch("app.main.TranscriptionService", return_value=mock_ts), \
             patch("app.main.SafetyService", return_value=mock_ss), \
             patch("app.main.OcrService", return_value=mock_ocr), \
             patch("app.main.VisionService", return_value=mock_vs):
            from app.main import app as main_app  # importação diferida intencional

            with TestClient(main_app) as client:
                response = client.post(
                    "/transcreverImagem",
                    files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
                )

        assert response.status_code == 404


class TestBothRoutersRegistered:
    def test_analysis_and_vision_routers_are_both_registered(self):
        """
        Tanto o analysis_router (/extrairTextoImagem) quanto o vision_router
        (/descreverImagem) devem estar registrados em app.main.app.

        Apenas a lista de rotas é inspecionada (sem instanciar TestClient),
        para não disparar o lifespan real de app.main e evitar carregamento
        de modelos/rede.
        Requirements: 8.9, 10.4, 12.3, 12.5, 12.6
        """
        from app.main import app as main_app  # importação diferida intencional

        route_paths = [route.path for route in main_app.routes]

        assert "/extrairTextoImagem" in route_paths, (
            f"Esperava /extrairTextoImagem nas rotas; rotas registradas: {route_paths}"
        )
        assert "/descreverImagem" in route_paths, (
            f"Esperava /descreverImagem nas rotas; rotas registradas: {route_paths}"
        )
