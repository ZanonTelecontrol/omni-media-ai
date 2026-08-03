# Feature: audio-transcription-api, Property 5: Arquivo temporário é sempre removido após processamento

"""
Property 5: Arquivo temporário é sempre removido após processamento

For any valid audio binary — regardless of whether the transcription succeeds
or raises any exception — no file should remain in the `uploads/` directory
after the response is returned by the endpoint.

The route handler uses an explicit try/finally block that always calls
remove_temp_file(temp_path), so this property must hold universally.

Validates: Requirements 2.5, 3.9
"""

from io import BytesIO
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes import router
from app.utils.upload_handler import UPLOADS_DIR


def _make_client(mock_service: MagicMock) -> TestClient:
    """Build a fresh TestClient for each hypothesis example."""
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.transcription_service = mock_service
    return TestClient(test_app, raise_server_exceptions=False)


@given(
    content=st.binary(min_size=1, max_size=100),
    transcription_outcome=st.one_of(
        st.text(),                          # success: transcribe returns a string
        st.just(RuntimeError("modelo indisponível")),
        st.just(ValueError("Áudio indecodificável")),
        st.just(OSError("disco cheio")),
        st.just(Exception("erro inesperado")),
    ),
)
@settings(max_examples=200)
def test_temp_file_always_cleaned_up(content: bytes, transcription_outcome):
    """
    Property 5: Arquivo temporário é sempre removido após processamento

    For any audio content and any transcription outcome (success or any exception),
    no temp file created during the request should remain in uploads/ afterwards.

    Validates: Requirements 2.5, 3.9
    """
    # --- Setup mock service ---
    mock_service = MagicMock()
    mock_service.is_available = True

    if isinstance(transcription_outcome, Exception):
        mock_service.transcribe.side_effect = transcription_outcome
    else:
        mock_service.transcribe.return_value = transcription_outcome

    # --- Ensure uploads/ exists and snapshot existing files ---
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    files_before = set(UPLOADS_DIR.iterdir())

    # --- Perform the request ---
    client = _make_client(mock_service)
    with client:
        client.post(
            "/transcreverAudio",
            files={"audio": ("test.wav", BytesIO(content), "audio/wav")},
        )

    # --- After the request completes, no new files should remain ---
    files_after = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    new_files = files_after - files_before

    assert not new_files, (
        f"Arquivo(s) temporário(s) não removido(s) após processamento: "
        f"{[str(f) for f in new_files]}"
    )
