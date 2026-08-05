"""
Regra de Classificação de Tipo de Imagem (Requirement 6).

Funções puras, sem I/O e sem qualquer dependência de `fastapi`/`starlette`:
este módulo é consumido pelo AnalysisRouter, mas não conhece HTTP.
"""

import string

# ---------------------------------------------------------------------------
# Conjunto de Caracteres Alfanuméricos (R6.9)
#
# Exclusivamente: letras ASCII A-Z / a-z, dígitos 0-9 e as letras acentuadas
# e o cedilha do português brasileiro, em maiúsculas e minúsculas.
# Espaços, tabulações, quebras de linha, pontuação e quaisquer outros símbolos
# ficam fora do conjunto e, portanto, fora da contagem.
# ---------------------------------------------------------------------------
_ACCENTED_LOWER = "áàâãéêíóôõúüç"
_ACCENTED_UPPER = "ÁÀÂÃÉÊÍÓÔÕÚÜÇ"

ALNUM_PTBR: frozenset[str] = frozenset(
    string.ascii_letters + string.digits + _ACCENTED_LOWER + _ACCENTED_UPPER
)

TYPE_DOCUMENT = "documento"
TYPE_IMAGE = "imagem"

# Chaves consultadas em `documents`, na ordem do Extrator de Documentos.
_DOCUMENT_KEYS = ("cpf", "cnpj", "rg", "cartao")


def count_alnum_ptbr(text: str) -> int:
    """
    Conta apenas os caracteres de ALNUM_PTBR (R6.9).

    Espaços, tabulações, quebras de linha, pontuação e quaisquer outros
    símbolos não contam.

    Deliberadamente NÃO usa str.isalnum(), que aceitaria dígitos e letras de
    qualquer script Unicode (ex: "٣", "ﬁ", "Ⅻ") e ampliaria o conjunto muito
    além do definido no Requirement 6.9.

    Args:
        text: Texto extraído pelo OcrService (pode ser vazio).

    Returns:
        Quantidade de Caracteres Alfanuméricos presentes em `text`,
        inteiro maior ou igual a zero. Nunca levanta exceção para entrada str.
    """
    return sum(1 for char in text if char in ALNUM_PTBR)


def classify_image_type(
    text: str,
    documents: dict[str, list[str]],
    min_chars: int,
) -> str:
    """
    Determina o Tipo de Imagem de uma imagem segura.

    Função total. Retorna sempre TYPE_DOCUMENT ou TYPE_IMAGE (R6.4).

    1. algum de documents["cpf"|"cnpj"|"rg"] não vazio → TYPE_DOCUMENT
       (sem contar caracteres e sem comparar com min_chars — R6.1)
    2. n = count_alnum_ptbr(text); n >= 1 e n >= min_chars → TYPE_DOCUMENT (R6.2)
    3. caso contrário → TYPE_IMAGE (R6.3)

    A condição `n >= 1` do passo 2 é o que garante o R6.10: texto vazio ou só
    whitespace é TYPE_IMAGE mesmo quando min_chars == 0.

    Args:
        text: Texto exato retornado por OcrService.extract_text().
        documents: Dicionário retornado por extract_documents(), com as chaves
            "cpf", "cnpj" e "rg". Chaves ausentes são tratadas como lista vazia.
        min_chars: Valor de OCR_DOCUMENT_MIN_CHARS, inteiro maior ou igual a zero.

    Returns:
        TYPE_DOCUMENT ou TYPE_IMAGE.
    """
    # Passo 1 — precedência do documento encontrado (R6.1).
    # Retorna antes de contar caracteres: nenhuma comparação com min_chars ocorre.
    for key in _DOCUMENT_KEYS:
        if documents.get(key):
            return TYPE_DOCUMENT

    # Passo 2 — densidade de texto (R6.2). O `n >= 1` implementa o R6.10.
    n = count_alnum_ptbr(text)
    if n >= 1 and n >= min_chars:
        return TYPE_DOCUMENT

    # Passo 3 — Imagem Comum (R6.3).
    return TYPE_IMAGE
