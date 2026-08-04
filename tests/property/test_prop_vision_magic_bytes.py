# Feature: image-analysis, Property 7: Magic bytes inválidos resultam em ValueError

"""
Property 7: Magic bytes inválidos resultam em 400 sem gravação em disco

Validates: Requirements 5.2

Para qualquer sequência de bytes cujos primeiros bytes não correspondam às
assinaturas de JPEG (\\xFF\\xD8\\xFF), PNG (\\x89PNG\\r\\n\\x1a\\n) ou
WebP (RIFF....WEBP), a função validate_magic_bytes() SHALL sempre levantar
ValueError — garantindo que nenhum arquivo com conteúdo inválido seja aceito.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.image_upload_handler import validate_magic_bytes

# ---------------------------------------------------------------------------
# Generator: bytes without any valid image magic bytes signature
# ---------------------------------------------------------------------------

invalid_image_bytes = st.binary(min_size=12).filter(
    lambda b: not (
        b[:3] == b'\xFF\xD8\xFF' or
        b[:8] == b'\x89PNG\r\n\x1a\n' or
        (b[:4] == b'RIFF' and b[8:12] == b'WEBP')
    )
)


# ---------------------------------------------------------------------------
# Property 7 — bytes without valid magic bytes always raise ValueError
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(content=invalid_image_bytes)
def test_invalid_magic_bytes_always_raises_value_error(content: bytes) -> None:
    """
    Validates: Requirements 5.2

    For any byte sequence whose leading bytes do not match the known
    signatures for JPEG, PNG, or WebP, validate_magic_bytes() must raise
    ValueError without any side effects (no file I/O performed by the
    function under test).
    """
    with pytest.raises(ValueError):
        validate_magic_bytes(content)
