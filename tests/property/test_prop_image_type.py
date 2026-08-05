# Feature: image-moderation, Property 19: A regra de Tipo de Imagem é total e obedece à precedência

"""
Property 19: A regra de Tipo de Imagem é total e obedece à precedência

Para qualquer string de texto, qualquer dicionário com as chaves `cpf`, `cnpj` e
`rg` mapeando para listas de strings e qualquer inteiro `min_chars >= 0`,
`classify_image_type()` retorna exatamente um valor de `{"documento", "imagem"}`:

- se ao menos uma das três listas é não vazia, o resultado é `"documento"` para
  todo `min_chars`, inclusive valores maiores que o comprimento do texto;
- se as três listas são vazias, o resultado é `"documento"` se e somente se a
  quantidade de Caracteres Alfanuméricos é `>= 1` e `>= min_chars`;
- texto vazio ou composto exclusivamente por whitespace resulta em `"imagem"`
  para todo `min_chars`, inclusive zero.

Validates: Requirements 6.1, 6.2, 6.3, 6.9, 6.10

O modelo de referência abaixo é reescrito de forma trivial e independente da
implementação (contagem por `str.count` sobre o conjunto declarado), para que a
comparação não replique a mesma expressão do código sob teste.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.image_type import (
    ALNUM_PTBR,
    TYPE_DOCUMENT,
    TYPE_IMAGE,
    classify_image_type,
    count_alnum_ptbr,
)

# --- estratégias do design (Testing Strategy) ---------------------------------

ptbr_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd", "Zs", "Po"),
        whitelist_characters="áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ\n\t",
    ),
    max_size=200,
)
whitespace_text = st.text(alphabet=" \t\n\r", max_size=20)  # inclui ""
ocr_text = st.one_of(ptbr_text, whitespace_text, st.just(""))

doc_lists = st.fixed_dictionaries(
    {
        "cpf": st.lists(st.from_regex(r"\A\d{11}\Z"), max_size=3),
        "cnpj": st.lists(st.from_regex(r"\A\d{14}\Z"), max_size=3),
        "rg": st.lists(st.from_regex(r"\A\d{7,9}[0-9X]?\Z"), max_size=3),
    }
)

min_chars_strategy = st.integers(min_value=0, max_value=500)

VALID_TYPES = {TYPE_DOCUMENT, TYPE_IMAGE}


# --- modelo de referência trivial --------------------------------------------


def reference_classify(text: str, documents: dict[str, list[str]], min_chars: int) -> str:
    """Modelo de referência independente da implementação sob teste."""
    if len(documents["cpf"]) > 0 or len(documents["cnpj"]) > 0 or len(documents["rg"]) > 0:
        return "documento"
    n = 0
    for char in ALNUM_PTBR:
        n += text.count(char)
    if n >= 1 and n >= min_chars:
        return "documento"
    return "imagem"


@given(text=ocr_text, documents=doc_lists, min_chars=min_chars_strategy)
@settings(max_examples=100)
def test_image_type_rule_matches_reference_model(
    text: str, documents: dict[str, list[str]], min_chars: int
):
    """
    Property 19: A regra de Tipo de Imagem é total e obedece à precedência

    Totalidade e equivalência com o modelo de referência trivial.

    Validates: Requirements 6.1, 6.2, 6.3, 6.9, 6.10
    """
    result = classify_image_type(text, documents, min_chars)

    assert result in VALID_TYPES, (
        f"Esperado um valor de {VALID_TYPES}, obtido {result!r} para "
        f"text={text!r}, documents={documents!r}, min_chars={min_chars!r}"
    )
    expected = reference_classify(text, documents, min_chars)
    assert result == expected, (
        f"Divergência do modelo de referência: esperado {expected!r}, obtido {result!r} "
        f"para text={text!r}, documents={documents!r}, min_chars={min_chars!r} "
        f"(alnum={count_alnum_ptbr(text)})"
    )


@given(
    text=ocr_text,
    documents=doc_lists,
    min_chars=min_chars_strategy,
    extra_doc=st.sampled_from(["cpf", "cnpj", "rg"]),
)
@settings(max_examples=100)
def test_document_precedence_holds_for_every_min_chars(
    text: str, documents: dict[str, list[str]], min_chars: int, extra_doc: str
):
    """
    Property 19: A regra de Tipo de Imagem é total e obedece à precedência

    Com ao menos uma lista de documentos não vazia, o resultado é "documento"
    para todo min_chars, inclusive valores maiores que o comprimento do texto.

    Validates: Requirements 6.1, 6.2
    """
    documents = dict(documents)
    documents[extra_doc] = list(documents[extra_doc]) + ["12345678901"]

    # min_chars deliberadamente acima do comprimento do texto, além do valor gerado.
    for candidate in (min_chars, len(text) + 1, len(text) + 1000):
        result = classify_image_type(text, documents, candidate)
        assert result == TYPE_DOCUMENT, (
            f"Precedência do documento violada: obtido {result!r} para "
            f"text={text!r}, documents={documents!r}, min_chars={candidate!r}"
        )


@given(text=whitespace_text, min_chars=min_chars_strategy)
@settings(max_examples=100)
def test_blank_text_without_documents_is_always_image(text: str, min_chars: int):
    """
    Property 19: A regra de Tipo de Imagem é total e obedece à precedência

    Texto vazio ou composto exclusivamente por whitespace, sem documentos,
    resulta em "imagem" para todo min_chars, inclusive zero.

    Validates: Requirements 6.3, 6.9, 6.10
    """
    empty_documents: dict[str, list[str]] = {"cpf": [], "cnpj": [], "rg": []}

    for candidate in (0, min_chars):
        result = classify_image_type(text, empty_documents, candidate)
        assert result == TYPE_IMAGE, (
            f"Texto branco deveria resultar em {TYPE_IMAGE!r}, obtido {result!r} "
            f"para text={text!r}, min_chars={candidate!r}"
        )
