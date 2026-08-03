# Feature: audio-transcription-api, Property 2: Arquivo acima do limite é sempre rejeitado com ValueError

import pytest
from unittest.mock import AsyncMock, MagicMock

from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.upload_handler import read_and_validate_size, MAX_FILE_SIZE_BYTES


def make_upload(size: int) -> MagicMock:
    """Cria um mock de UploadFile cujo read() retorna exatamente `size` bytes."""
    upload = MagicMock()
    upload.read = AsyncMock(return_value=b"x" * size)
    return upload


@given(size=st.integers(min_value=MAX_FILE_SIZE_BYTES + 1, max_value=MAX_FILE_SIZE_BYTES + 1000))
@settings(max_examples=200)
@pytest.mark.asyncio
async def test_oversized_file_raises_value_error(size: int) -> None:
    """
    **Validates: Requirements 1.5, 3.3**

    Para qualquer tamanho estritamente superior a MAX_FILE_SIZE_BYTES,
    read_and_validate_size deve levantar ValueError.
    """
    upload = make_upload(size)
    with pytest.raises(ValueError):
        await read_and_validate_size(upload)


@given(size=st.integers(min_value=0, max_value=1000))
@settings(max_examples=200)
@pytest.mark.asyncio
async def test_valid_size_returns_bytes_intact(size: int) -> None:
    """
    **Validates: Requirements 1.5, 3.3**

    Para qualquer tamanho entre 0 e 1000 bytes (bem dentro do limite de 100 MB),
    read_and_validate_size deve retornar os bytes exatamente como recebidos.
    """
    expected = b"x" * size
    upload = make_upload(size)
    result = await read_and_validate_size(upload)
    assert result == expected
