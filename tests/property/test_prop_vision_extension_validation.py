# Feature: image-analysis, Property 2 and 4: Extensão inválida sempre resulta em 400 sem escrita em disco / Validação de extensão é case-insensitive

"""
Property 2: Extensão inválida sempre resulta em 400 sem escrita em disco

Para qualquer extensão de arquivo que não pertença ao conjunto {jpg, jpeg, png, webp},
validate_image_extension() deve levantar ValueError — garantindo que nenhuma escrita
em disco ocorra antes da validação.

Property 4: Validação de extensão é case-insensitive

Para qualquer extensão pertencente a {jpg, jpeg, png, webp} expressa em qualquer
combinação de maiúsculas e minúsculas, validate_image_extension() deve aceitar a
extensão como válida e retornar a extensão em minúsculas.

Validates: Requirements 1.3, 1.5, 5.1
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.image_upload_handler import validate_image_extension, ACCEPTED_IMAGE_EXTENSIONS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_EXTENSIONS = sorted(ACCEPTED_IMAGE_EXTENSIONS)  # ["jpeg", "jpg", "png", "webp"]


def _vary_case(ext: str, mask: str) -> str:
    """Apply case mask to extension: each bit in mask drives upper/lower for each letter."""
    result = []
    for i, ch in enumerate(ext):
        if i < len(mask) and mask[i].isupper():
            result.append(ch.upper())
        else:
            result.append(ch.lower())
    return "".join(result)


# ---------------------------------------------------------------------------
# Property 4 — valid extensions in any case combination are always accepted
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    base=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll")),
        min_size=1,
        max_size=8,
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
    Validates: Requirements 1.5

    For any valid image extension in any case combination appended to any base
    filename, validate_image_extension must NOT raise and must return the
    lowercase canonical extension.
    """
    cased_ext = _vary_case(ext, mask)
    filename = f"{base}.{cased_ext}"

    result = validate_image_extension(filename)

    assert result == ext.lower(), (
        f"Expected lowercase extension '{ext.lower()}' but got '{result}' "
        f"for filename '{filename}'"
    )


# ---------------------------------------------------------------------------
# Property 2 — invalid extensions always raise ValueError (no disk write)
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    invalid_ext=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        min_size=1,
        max_size=10,
    ).filter(
        lambda s: s.lower() not in ACCEPTED_IMAGE_EXTENSIONS and "." not in s
    ),
    base=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll")),
        min_size=1,
        max_size=8,
    ),
)
def test_invalid_extension_always_raises_value_error(invalid_ext: str, base: str) -> None:
    """
    Validates: Requirements 1.3, 5.1

    For any extension that does not belong to ACCEPTED_IMAGE_EXTENSIONS
    (case-insensitively), validate_image_extension must raise ValueError,
    ensuring no disk write operation can proceed.
    """
    filename = f"{base}.{invalid_ext}"

    with pytest.raises(ValueError):
        validate_image_extension(filename)


# ---------------------------------------------------------------------------
# Property 2 (edge case) — None or empty filename always raises ValueError
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    filename=st.one_of(
        st.none(),
        st.just(""),
        st.text(
            alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
            min_size=1,
            max_size=20,
        ).filter(lambda s: "." not in s),
    )
)
def test_missing_or_no_extension_raises_value_error(filename: str | None) -> None:
    """
    Validates: Requirements 1.3, 5.1

    For None, empty string, or filenames without a dot (no extension),
    validate_image_extension must raise ValueError.
    """
    with pytest.raises(ValueError):
        validate_image_extension(filename)
