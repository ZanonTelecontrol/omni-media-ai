# Feature: document-extraction, Property 8: Preservação do comportamento de erro existente

"""
Property 8: Preservação do comportamento de erro existente

For any exception raised by TranscriptionService.transcribe (ValueError, OSError,
RuntimeError, or generic Exception), the route must return the same HTTP status code
and error response structure that it returned before this feature was introduced,
and extract_documents must NOT be called in any of these error scenarios.

Validates: Requirements 4.3, 5.3
"""

from io import BytesIO
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes import router
from app.utils.upload_handler import UPLOADS_DIR

# ---------------------------------------------------------------------------
# Exception → expected HTTP status code mapping
#
# Matches the error handling logic in app/routes.py:
#   ValueError with "Extensão"/"extensão" → 415  (but those are from validate_extension)
#   ValueError with "100 MB"/"excede"     → 413  (from read_and_validate_size)
#   ValueError (other)                    → 422  (e.g. "corrompido" from transcribe)
#   OSError                               → 507
#   RuntimeError                          → 503
#   Exception (generic)                   → 500
# ---------------------------------------------------------------------------

_EXCEPTION_TO_STATUS = {
    ValueError: 422,
    OSError: 507,
    RuntimeError: 503,
    Exception: 500,
}


def _expected_status(exc: BaseException) -> int:
    """Return the HTTP status code the route should produce for a given exception."""
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "Extensão" in msg or "extensão" in msg:
            return 415
        if "100 MB" in msg or "excede" in msg:
            return 413
        return 422
    if isinstance(exc, OSError):
        return 507
    if isinstance(exc, RuntimeError):
        return 503
    # Covers Exception and any other unexpected type
    return 500


# ---------------------------------------------------------------------------
# Hypothesis strategy: one of the four representative exceptions
# ---------------------------------------------------------------------------

_EXCEPTIONS = [
    ValueError("corrompido"),
    OSError(),
    RuntimeError("modelo"),
    Exception("genérica"),
]


@settings(max_examples=100)
@given(exc=st.sampled_from(_EXCEPTIONS))
def test_error_behavior_preserved_and_extract_documents_not_called(exc: BaseException):
    """
    Property 8: Preservação do comportamento de erro existente

    For each exception raised by transcription_service.transcribe, verifies:
    1. The HTTP status code matches the pre-feature error-handling mapping.
    2. The response body has exactly {"success": false, "erro": <str>} structure.
    3. extract_documents is NOT called (it should only run on successful transcription).

    Validates: Requirements 4.3, 5.3
    """
    mock_service = MagicMock()
    mock_service.is_available = True
    mock_service.transcribe.side_effect = exc

    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    with patch("app.utils.document_extractor.extract_documents") as mock_extract:
        with TestClient(test_app) as client:
            files = {"audio": ("test.wav", BytesIO(b"audio content"), "audio/wav")}
            response = client.post("/transcreverAudio", files=files)

        # --- 1. Status code must match pre-feature behavior ---
        expected_status = _expected_status(exc)
        assert response.status_code == expected_status, (
            f"Exception {exc!r} should produce HTTP {expected_status}, "
            f"but got {response.status_code}"
        )

        # --- 2. Error response structure: {"success": false, "erro": <str>} ---
        body = response.json()
        assert set(body.keys()) == {"success", "erro"}, (
            f"Error response must have exactly keys {{'success', 'erro'}}, "
            f"but got {set(body.keys())!r} for exception {exc!r}"
        )
        assert body["success"] is False, (
            f"'success' must be false in error response, got {body['success']!r}"
        )
        assert isinstance(body["erro"], str), (
            f"'erro' must be a string, got {type(body['erro']).__name__!r}"
        )
        assert body["erro"], (
            f"'erro' message must be non-empty for exception {exc!r}"
        )

        # --- 3. extract_documents must NOT be called on error paths ---
        mock_extract.assert_not_called()
