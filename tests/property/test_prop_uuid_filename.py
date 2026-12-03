# Feature: audio-transcription-api, Property 3: Nome do arquivo temporário é sempre UUID v4 com extensão original

"""
Property 3: Nome do arquivo temporário é sempre UUID v4 com extensão original

Validates: Requirements 1.6

Para qualquer conteúdo válido e qualquer extensão do conjunto Accepted_Formats,
o caminho retornado por save_temp_file deve ter o formato <uuid-v4>.<ext>,
onde <uuid-v4> é um UUID versão 4 válido e <ext> é a extensão fornecida
em minúsculas.
"""

import re
import uuid
import pytest
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.upload_handler import (
    ACCEPTED_EXTENSIONS,
    save_temp_file,
    remove_temp_file,
)
from app.utils.config import get_uploads_dir

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UUID_V4_PATTERN = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.[a-z0-9]+$'
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def ensure_uploads_dir():
    """Ensure the uploads/ directory exists before each test."""
    Path(get_uploads_dir()).mkdir(parents=True, exist_ok=True)
    yield


# ---------------------------------------------------------------------------
# Property 3 — saved filename is always UUID v4 with original extension
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    content=st.binary(min_size=0, max_size=100),
    extension=st.sampled_from(sorted(ACCEPTED_EXTENSIONS)),
)
def test_saved_filename_is_uuid_v4(content: bytes, extension: str) -> None:
    """
    Validates: Requirements 1.6

    For any binary content and any extension from ACCEPTED_EXTENSIONS,
    the filename returned by save_temp_file must follow the pattern
    <uuid-v4>.<ext>, where:
    - The full name matches the UUID v4 regex pattern
    - The stem is a valid UUID v4 (uuid.UUID(stem, version=4) does not raise)
    - The suffix equals the provided extension
    """
    path: Path | None = None
    try:
        path = save_temp_file(content, extension)
        name = path.name  # e.g. "550e8400-e29b-41d4-a716-446655440000.mp3"

        # 1. Full name matches UUID v4 + extension pattern
        assert UUID_V4_PATTERN.match(name), (
            f"Filename '{name}' does not match UUID v4 pattern for extension '{extension}'"
        )

        # 2. Stem is a valid UUID v4
        stem = path.stem
        parsed = uuid.UUID(stem, version=4)
        assert str(parsed) == stem, (
            f"UUID stem '{stem}' round-trips to '{parsed}', expected exact match"
        )

        # 3. Extension matches the provided extension
        suffix = path.suffix.lstrip(".")
        assert suffix == extension, (
            f"Expected extension '{extension}' but got '{suffix}' in filename '{name}'"
        )

    finally:
        remove_temp_file(path)
