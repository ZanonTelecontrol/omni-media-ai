"""
Leitura e validação das variáveis de ambiente da feature de moderação de imagem.

Todas as funções deste módulo são **totais**: qualquer conteúdo de ambiente
(ausente, vazio, texto arbitrário, notação científica, negativo, fracionário ou
fora de intervalo) produz um valor válido do domínio documentado, registrando
`logger.warning` sempre que o valor padrão é aplicado (R8.2, R8.4, R8.6).

O ambiente é lido em **tempo de uso**, não em tempo de import: o Threshold é
lido a cada `classify()` e o `min_chars` a cada requisição, o que permite
recalibrar sem reiniciar a Application.

Este módulo é consumido por `SafetyService` e `OcrService` e por isso não
importa nenhum símbolo de `fastapi` ou `starlette`.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_SAFETY_THRESHOLD = 0.5
DEFAULT_SAFETY_MODEL_VARIANT = "s"
VALID_MODEL_VARIANTS = frozenset({"xs", "s", "m", "l"})
DEFAULT_SAFETY_TIMEOUT_MS = 5000
DEFAULT_OCR_DOCUMENT_MIN_CHARS = 40
DEFAULT_OCR_LANGUAGE = "por"

ENV_SAFETY_THRESHOLD = "SAFETY_THRESHOLD"
ENV_SAFETY_MODEL_VARIANT = "SAFETY_MODEL_VARIANT"
ENV_SAFETY_TIMEOUT_MS = "SAFETY_TIMEOUT_MS"
ENV_OCR_DOCUMENT_MIN_CHARS = "OCR_DOCUMENT_MIN_CHARS"
ENV_OCR_LANGUAGE = "OCR_LANGUAGE"


def get_safety_threshold() -> float:
    """
    Lê `SAFETY_THRESHOLD` como float em [0.0, 1.0] (R8.1).

    Valor ausente, não convertível para float, `nan`, infinito ou fora do
    intervalo resulta em `DEFAULT_SAFETY_THRESHOLD` com aviso no log (R8.2).
    """
    raw = os.getenv(ENV_SAFETY_THRESHOLD)
    if raw is None:
        return _default(ENV_SAFETY_THRESHOLD, DEFAULT_SAFETY_THRESHOLD, "ausente")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _default(
            ENV_SAFETY_THRESHOLD, DEFAULT_SAFETY_THRESHOLD, f"inválido ({raw!r})"
        )
    # A comparação encadeada descarta nan (toda comparação é falsa) e infinitos.
    if not 0.0 <= value <= 1.0:
        return _default(
            ENV_SAFETY_THRESHOLD,
            DEFAULT_SAFETY_THRESHOLD,
            f"fora do intervalo [0.0, 1.0] ({raw!r})",
        )
    return value


def get_safety_model_variant() -> str:
    """
    Lê `SAFETY_MODEL_VARIANT` restrito a `{"xs", "s", "m", "l"}` (R8.3).

    Valor ausente ou fora do conjunto resulta em
    `DEFAULT_SAFETY_MODEL_VARIANT` com aviso no log (R8.4).
    """
    raw = os.getenv(ENV_SAFETY_MODEL_VARIANT)
    if raw is None:
        return _default(
            ENV_SAFETY_MODEL_VARIANT, DEFAULT_SAFETY_MODEL_VARIANT, "ausente"
        )
    if raw not in VALID_MODEL_VARIANTS:
        return _default(
            ENV_SAFETY_MODEL_VARIANT,
            DEFAULT_SAFETY_MODEL_VARIANT,
            f"fora de {{xs, s, m, l}} ({raw!r})",
        )
    return raw


def get_safety_timeout_ms() -> int:
    """
    Lê `SAFETY_TIMEOUT_MS` como inteiro maior que zero (R8.5).

    Valor ausente, não convertível para inteiro (inclusive fracionário ou em
    notação científica) ou menor ou igual a zero resulta em
    `DEFAULT_SAFETY_TIMEOUT_MS` com aviso no log (R8.6).
    """
    raw = os.getenv(ENV_SAFETY_TIMEOUT_MS)
    if raw is None:
        return _default(ENV_SAFETY_TIMEOUT_MS, DEFAULT_SAFETY_TIMEOUT_MS, "ausente")
    value = _parse_int(raw)
    if value is None or value <= 0:
        return _default(
            ENV_SAFETY_TIMEOUT_MS,
            DEFAULT_SAFETY_TIMEOUT_MS,
            f"não é inteiro maior que zero ({raw!r})",
        )
    return value


def get_ocr_document_min_chars() -> int:
    """
    Lê `OCR_DOCUMENT_MIN_CHARS` como inteiro maior ou igual a zero (R8.7).

    Valor ausente, não convertível para inteiro ou negativo resulta em
    `DEFAULT_OCR_DOCUMENT_MIN_CHARS` com aviso no log.
    """
    raw = os.getenv(ENV_OCR_DOCUMENT_MIN_CHARS)
    if raw is None:
        return _default(
            ENV_OCR_DOCUMENT_MIN_CHARS, DEFAULT_OCR_DOCUMENT_MIN_CHARS, "ausente"
        )
    value = _parse_int(raw)
    if value is None or value < 0:
        return _default(
            ENV_OCR_DOCUMENT_MIN_CHARS,
            DEFAULT_OCR_DOCUMENT_MIN_CHARS,
            f"não é inteiro maior ou igual a zero ({raw!r})",
        )
    return value


def get_ocr_language() -> str:
    """
    Lê `OCR_LANGUAGE`, com padrão `"por"` (R8.8).

    Um código de idioma configurado é repassado exatamente como veio do
    ambiente. Valor ausente, vazio ou composto apenas de espaços em branco
    resulta em `DEFAULT_OCR_LANGUAGE` com aviso no log.
    """
    raw = os.getenv(ENV_OCR_LANGUAGE)
    if raw is None:
        return _default(ENV_OCR_LANGUAGE, DEFAULT_OCR_LANGUAGE, "ausente")
    if not raw.strip():
        return _default(ENV_OCR_LANGUAGE, DEFAULT_OCR_LANGUAGE, "vazio")
    return raw


def _parse_int(raw: str) -> int | None:
    """Converte `raw` para `int`, retornando `None` quando não é um inteiro."""
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _default(name: str, default_value, reason: str):
    """Registra o aviso exigido pelo R8 e devolve o valor padrão da variável."""
    logger.warning("%s %s: usando padrão %r", name, reason, default_value)
    return default_value
