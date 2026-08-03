# Feature: document-extraction, Property 5: Invariante de interface — qualquer string retorna dict com três chaves

"""
Property 5: Invariante de interface — qualquer string retorna dict com três chaves

For any string input (including empty string, Unicode characters, special characters,
whitespace-only), extract_documents must return a Python dict with exactly the keys
"cpf", "cnpj", and "rg", each mapping to a list[str], without raising any exception.

Validates: Requirements 1.4, 2.4, 3.4, 5.2
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.document_extractor import extract_documents

EXPECTED_KEYS = {"cpf", "cnpj", "rg"}


@given(text=st.text())
@settings(max_examples=100)
def test_interface_invariant_returns_dict_with_three_keys(text: str):
    """
    Property 5: Invariante de interface — qualquer string retorna dict com três chaves

    For any Unicode string (including empty), extract_documents must:
    - Return a dict (never raise an exception)
    - Have exactly the keys "cpf", "cnpj", "rg"
    - Map each key to a list[str]

    Validates: Requirements 1.4, 2.4, 3.4, 5.2
    """
    result = extract_documents(text)

    assert isinstance(result, dict), (
        f"Expected dict, got {type(result).__name__!r} for input {text!r}"
    )
    assert set(result.keys()) == EXPECTED_KEYS, (
        f"Expected keys {EXPECTED_KEYS}, got {set(result.keys())} for input {text!r}"
    )
    for key in EXPECTED_KEYS:
        assert isinstance(result[key], list), (
            f"Expected result[{key!r}] to be list, got {type(result[key]).__name__!r} "
            f"for input {text!r}"
        )
        for item in result[key]:
            assert isinstance(item, str), (
                f"Expected all items in result[{key!r}] to be str, "
                f"got {type(item).__name__!r} for input {text!r}"
            )


# Feature: document-extraction, Property 1: Round-trip CPF pontuado → normalizado

r"""
Property 1: Round-trip CPF pontuado → normalizado

For any CPF in the fully-punctuated format (DDD.DDD.DDD-DD), when inserted in a
neutral text and processed by extract_documents, the normalized form (11 digits,
no punctuation) must appear in result["cpf"].

Validates: Requirements 1.1, 1.2, 7.2
"""

import re


@given(cpf=st.from_regex(r'\d{3}\.\d{3}\.\d{3}-\d{2}', fullmatch=True))
@settings(max_examples=100)
def test_cpf_round_trip_pontuado_normalizado(cpf: str):
    r"""
    Property 1: Round-trip CPF pontuado → normalizado

    For any CPF in the fully-punctuated format \d{3}.\d{3}.\d{3}-\d{2}, when
    inserted in a neutral text, extract_documents must return its normalized form
    (11 digits only) in result["cpf"].

    Validates: Requirements 1.1, 1.2, 7.2
    """
    normalized = re.sub(r'\D', '', cpf)
    text = f"O CPF é {cpf}."

    result = extract_documents(text)

    assert normalized in result["cpf"], (
        f"Expected normalized CPF {normalized!r} (from {cpf!r}) to be in "
        f"result['cpf']={result['cpf']!r} for text {text!r}"
    )


# Feature: document-extraction, Property 2: Round-trip CNPJ pontuado → normalizado

"""
Property 2: Round-trip CNPJ pontuado → normalizado

For any CNPJ in fully-punctuated format (DD.DDD.DDD/DDDD-DD), when inserted in a
neutral text and processed by extract_documents, the result must contain that CNPJ
in its normalized form (14 digits, no punctuation) in result["cnpj"].

Validates: Requirements 2.1, 2.2, 7.3
"""

import re


@given(cnpj=st.from_regex(r'\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}', fullmatch=True))
@settings(max_examples=100)
def test_cnpj_round_trip_pontuado_normalizado(cnpj: str):
    """
    Property 2: Round-trip CNPJ pontuado → normalizado

    For any fully-punctuated CNPJ string, extract_documents must:
    - Detect the CNPJ when embedded in neutral text
    - Return its normalized form (digits only, no punctuation) in result["cnpj"]

    Validates: Requirements 2.1, 2.2, 7.3
    """
    normalized = re.sub(r'\D', '', cnpj)
    text = f"O CNPJ é {cnpj}."

    result = extract_documents(text)

    assert normalized in result["cnpj"], (
        f"Expected normalized CNPJ {normalized!r} to be in result['cnpj'], "
        f"but got {result['cnpj']} for input CNPJ {cnpj!r}"
    )


# Feature: document-extraction, Property 3: Round-trip RG pontuado → normalizado

"""
Property 3: Round-trip RG pontuado → normalizado

For any RG in the fully-punctuated format (\\d{1,2}\\.\\d{3}\\.\\d{3}-[0-9X]),
when embedded in a neutral text and processed by extract_documents, the result
must contain that RG in normalised form (digits + optional uppercase X, no dots
or dashes) in result["rg"].

Validates: Requirements 3.1, 3.2
"""

import re


@given(rg=st.from_regex(r'\d{1,2}\.\d{3}\.\d{3}-[0-9X]', fullmatch=True))
@settings(max_examples=100)
def test_rg_round_trip_pontuado_normalizado(rg: str):
    """
    Property 3: Round-trip RG pontuado → normalizado

    For any RG in the fully-punctuated format, extract_documents must return
    its normalised form (dots and dashes removed, uppercase preserved) inside
    result["rg"].

    Validates: Requirements 3.1, 3.2
    """
    normalised = re.sub(r'[.\-]', '', rg).upper()
    text = f"O RG é {rg}."

    result = extract_documents(text)

    assert normalised in result["rg"], (
        f"Expected normalised RG {normalised!r} in result['rg'], "
        f"but got {result['rg']!r} for input RG {rg!r}"
    )


# Feature: document-extraction, Property 4: Deduplicação preserva unicidade e ordem de primeira ocorrência

"""
Property 4: Deduplicação preserva unicidade e ordem de primeira ocorrência

For any list of distinct CPFs where some are repeated in the text, extract_documents
must return each CPF exactly once in result["cpf"], and the order must correspond to
the first occurrence in the text.

Validates: Requirements 6.1, 6.2, 7.1
"""


@given(cpfs=st.lists(
    st.from_regex(r'\d{3}\.\d{3}\.\d{3}-\d{2}', fullmatch=True),
    min_size=2,
    max_size=5,
    unique=True,
))
@settings(max_examples=100)
def test_deduplication_preserves_uniqueness_and_order(cpfs: list):
    """
    Property 4: Deduplicação preserva unicidade e ordem de primeira ocorrência

    Build a text that contains all CPFs followed by a repeat of the first CPF,
    then verify:
    1. result["cpf"] has the same length as the number of unique CPFs
    2. The order of result["cpf"] matches the first-occurrence order in the text

    Validates: Requirements 6.1, 6.2, 7.1
    """
    # Build text: all distinct CPFs + first CPF repeated at the end
    cpfs_with_duplicate = cpfs + cpfs[:1]
    text = " ".join(cpfs_with_duplicate)

    result = extract_documents(text)

    # Normalize all input CPFs for comparison (remove non-digits)
    unique_normalized = [re.sub(r'\D', '', cpf) for cpf in cpfs]

    # 1. Length must equal number of unique CPFs (duplicates removed)
    assert len(result["cpf"]) == len(unique_normalized), (
        f"Expected {len(unique_normalized)} unique CPFs, got {len(result['cpf'])} "
        f"in result['cpf']={result['cpf']!r} for input CPFs={cpfs!r}"
    )

    # 2. Order must match first-occurrence order in the text
    assert result["cpf"] == unique_normalized, (
        f"Expected order {unique_normalized!r}, got {result['cpf']!r} "
        f"for input CPFs={cpfs!r} (text={text!r})"
    )
