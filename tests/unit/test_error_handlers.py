"""
Unit tests for app/utils/error_handlers.py

Covers:
- error_response() produces correct status_code and body {"success": false, "erro": ...}
- Each MSG_* constant matches the exact text specified in requirements 3.1–3.7
"""

import json
import pytest
from app.utils.error_handlers import (
    error_response,
    MSG_FIELD_MISSING,
    MSG_FORMAT_INVALID,
    MSG_TOO_LARGE,
    MSG_DISK_FULL,
    MSG_AUDIO_CORRUPT,
    MSG_SERVICE_UNAVAIL,
    MSG_INTERNAL_ERROR,
)


# ---------------------------------------------------------------------------
# error_response() — status code and body shape
# ---------------------------------------------------------------------------

class TestErrorResponse:
    """Tests for the error_response helper function."""

    def test_status_code_is_propagated(self):
        response = error_response(400, "some error")
        assert response.status_code == 400

    def test_status_code_422(self):
        response = error_response(422, "missing field")
        assert response.status_code == 422

    def test_status_code_413(self):
        response = error_response(413, "too large")
        assert response.status_code == 413

    def test_status_code_415(self):
        response = error_response(415, "bad format")
        assert response.status_code == 415

    def test_status_code_500(self):
        response = error_response(500, "internal error")
        assert response.status_code == 500

    def test_status_code_503(self):
        response = error_response(503, "unavailable")
        assert response.status_code == 503

    def test_status_code_507(self):
        response = error_response(507, "disk full")
        assert response.status_code == 507

    def _parse_body(self, response):
        """Helper: decode JSONResponse body to dict."""
        return json.loads(response.body)

    def test_body_success_is_false(self):
        response = error_response(500, "something went wrong")
        body = self._parse_body(response)
        assert body["success"] is False

    def test_body_erro_matches_message(self):
        message = "my custom error message"
        response = error_response(400, message)
        body = self._parse_body(response)
        assert body["erro"] == message

    def test_body_has_exactly_two_keys(self):
        response = error_response(500, "err")
        body = self._parse_body(response)
        assert set(body.keys()) == {"success", "erro"}

    def test_body_with_empty_message(self):
        response = error_response(400, "")
        body = self._parse_body(response)
        assert body["success"] is False
        assert body["erro"] == ""

    def test_body_with_unicode_message(self):
        message = "Erro de codificação: áudio corrompido 🎵"
        response = error_response(422, message)
        body = self._parse_body(response)
        assert body["erro"] == message

    def test_returns_json_response_type(self):
        from fastapi.responses import JSONResponse
        response = error_response(500, "err")
        assert isinstance(response, JSONResponse)


# ---------------------------------------------------------------------------
# MSG_* constants — exact text from requirements 3.1–3.7
# ---------------------------------------------------------------------------

class TestMessageConstants:
    """Verify each MSG_* constant matches the exact text from the requirements."""

    def test_msg_field_missing(self):
        # Requirement 3.1
        assert MSG_FIELD_MISSING == "Campo 'audio' ausente ou inválido."

    def test_msg_format_invalid(self):
        # Requirement 3.2 — mensagem deriva de ACCEPTED_EXTENSIONS
        from app.utils.upload_handler import accepted_audio_formats_label

        assert MSG_FORMAT_INVALID == (
            "Formato de arquivo não suportado. "
            f"Formatos aceitos: {accepted_audio_formats_label()}."
        )
        assert "oga" in MSG_FORMAT_INVALID
        assert "opus" in MSG_FORMAT_INVALID

    def test_msg_too_large(self):
        # Requirement 3.3
        assert MSG_TOO_LARGE == "Arquivo muito grande. Tamanho máximo permitido: 100 MB."

    def test_msg_disk_full(self):
        # Requirement 3.4
        assert MSG_DISK_FULL == "Espaço insuficiente para processar o arquivo."

    def test_msg_audio_corrupt(self):
        # Requirement 3.5
        assert MSG_AUDIO_CORRUPT == (
            "O arquivo de áudio não pôde ser decodificado. "
            "Verifique se o arquivo não está corrompido."
        )

    def test_msg_service_unavail(self):
        # Requirement 3.6
        assert MSG_SERVICE_UNAVAIL == (
            "Serviço de transcrição indisponível. Tente novamente em instantes."
        )

    def test_msg_internal_error(self):
        # Requirement 3.7
        assert MSG_INTERNAL_ERROR == "Erro interno ao processar o áudio."

    def test_all_constants_are_strings(self):
        constants = [
            MSG_FIELD_MISSING,
            MSG_FORMAT_INVALID,
            MSG_TOO_LARGE,
            MSG_DISK_FULL,
            MSG_AUDIO_CORRUPT,
            MSG_SERVICE_UNAVAIL,
            MSG_INTERNAL_ERROR,
        ]
        for const in constants:
            assert isinstance(const, str), f"Expected str, got {type(const)}: {const!r}"

    def test_all_constants_are_non_empty(self):
        constants = [
            MSG_FIELD_MISSING,
            MSG_FORMAT_INVALID,
            MSG_TOO_LARGE,
            MSG_DISK_FULL,
            MSG_AUDIO_CORRUPT,
            MSG_SERVICE_UNAVAIL,
            MSG_INTERNAL_ERROR,
        ]
        for const in constants:
            assert const.strip(), f"Constant should not be empty or whitespace-only: {const!r}"


# ---------------------------------------------------------------------------
# Integration: error_response used with MSG_* constants
# ---------------------------------------------------------------------------

class TestErrorResponseWithConstants:
    """Verify that error_response works correctly when called with MSG_* constants."""

    def _parse_body(self, response):
        return json.loads(response.body)

    def test_422_with_field_missing(self):
        response = error_response(422, MSG_FIELD_MISSING)
        assert response.status_code == 422
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_FIELD_MISSING}

    def test_415_with_format_invalid(self):
        response = error_response(415, MSG_FORMAT_INVALID)
        assert response.status_code == 415
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_FORMAT_INVALID}

    def test_413_with_too_large(self):
        response = error_response(413, MSG_TOO_LARGE)
        assert response.status_code == 413
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_TOO_LARGE}

    def test_507_with_disk_full(self):
        response = error_response(507, MSG_DISK_FULL)
        assert response.status_code == 507
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_DISK_FULL}

    def test_422_with_audio_corrupt(self):
        response = error_response(422, MSG_AUDIO_CORRUPT)
        assert response.status_code == 422
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_AUDIO_CORRUPT}

    def test_503_with_service_unavail(self):
        response = error_response(503, MSG_SERVICE_UNAVAIL)
        assert response.status_code == 503
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_SERVICE_UNAVAIL}

    def test_500_with_internal_error(self):
        response = error_response(500, MSG_INTERNAL_ERROR)
        assert response.status_code == 500
        body = self._parse_body(response)
        assert body == {"success": False, "erro": MSG_INTERNAL_ERROR}
