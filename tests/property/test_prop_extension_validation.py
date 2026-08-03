# Feature: audio-transcription-api, Property 1: Validação de extensão é case-insensitive e exaustiva

"""
Property 1: Validação de extensão é case-insensitive e exaustiva

Validates: Requirements 1.3, 1.4, 3.2

Para qualquer nome de arquivo com extensão em qualquer combinação de
maiúsculas/minúsculas pertencente ao conjunto {mp3, wav, ogg, m4a, flac},
a função validate_extension deve aceitar o arquivo; para qualquer extensão
fora desse conjunto (incluindo ausência de extensão), deve rejeitar.
"""

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from app.utils.upload_handler import validate_extension, ACCEPTED_EXTENSIONS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_EXTENSIONS = sorted(ACCEPTED_EXTENSIONS)  # ["flac", "m4a", "mp3", "ogg", "wav"]


def _vary_case(ext: str, mask: str) -> str:
    """Apply case mask to extension: each letter in mask drives upper/lower."""
    result = []
    for i, ch in enumerate(ext):
        if i < len(mask) and mask[i].isupper():
            result.append(ch.upper())
        else:
            result.append(ch.lower())
    return "".join(result)


# ---------------------------------------------------------------------------
# Property 1a — valid extensions in any case combination are always accepted
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    base=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll")),
        min_size=1,
        max_size=5,
    ),
    ext=st.sampled_from(VALID_EXTENSIONS),
    mask=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll")),
        min_size=1,
        max_size=5,
    ),
)
def test_valid_extension_any_case_is_accepted(base: str, ext: str, mask: str) -> None:
    """
    Validates: Requirements 1.3, 1.4, 3.2

    For any valid extension in any case combination appended to any base
    filename, validate_extension must NOT raise and must return the
    lowercase canonical extension.
    """
    cased_ext = _vary_case(ext, mask)
    filename = f"{base}.{cased_ext}"

    result = validate_extension(filename)

    assert result == ext.lower(), (
        f"Expected lowercase extension '{ext.lower()}' but got '{result}' "
        f"for filename '{filename}'"
    )


# ---------------------------------------------------------------------------
# Property 1b — invalid extensions are always rejected with ValueError
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    invalid_ext=st.text(min_size=1, max_size=10).filter(
        lambda s: s.lower() not in ACCEPTED_EXTENSIONS and "." not in s
    ),
    base=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll")),
        min_size=1,
        max_size=5,
    ),
)
def test_invalid_extension_is_always_rejected(invalid_ext: str, base: str) -> None:
    """
    Validates: Requirements 1.3, 1.4, 3.2

    For any extension that does not belong to ACCEPTED_EXTENSIONS
    (case-insensitively), validate_extension must raise ValueError.
    """
    filename = f"{base}.{invalid_ext}"

    with pytest.raises(ValueError):
        validate_extension(filename)
