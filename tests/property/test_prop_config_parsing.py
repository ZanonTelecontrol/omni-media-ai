# Feature: image-moderation, Property 21: A leitura de configuração é total

"""
Property 21: A leitura de configuração é total

Para qualquer conteúdo de variável de ambiente — ausência, string vazia, texto
arbitrário, notação científica, número negativo, número fracionário e valor fora
do intervalo permitido — cada função de leitura de configuração retorna um valor
do tipo declarado e dentro do domínio válido (`SAFETY_THRESHOLD` em
`[0.0, 1.0]`, `SAFETY_MODEL_VARIANT` em `{xs, s, m, l}`, `SAFETY_TIMEOUT_MS`
inteiro maior que zero, `OCR_DOCUMENT_MIN_CHARS` inteiro maior ou igual a zero),
sem levantar exceção; e sempre que o valor lido está fora do domínio válido ou
está ausente, o valor retornado é exatamente o padrão documentado e um registro
de log de nível `WARNING` é emitido.

Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.utils import config

CONFIG_LOGGER = "app.utils.config"

# Estratégia `env_values` do design: ausência, string vazia, texto arbitrário,
# notação científica / nan / inf (via repr de float), negativos e inteiros
# fora de intervalo.
# O filtro de `\x00` é imposto pelo `os.environ` do sistema, que rejeita byte
# nulo no valor — não é uma restrição do domínio sob teste.
env_values = st.one_of(
    st.none(),
    st.just(""),
    st.text(max_size=20).filter(lambda s: "\x00" not in s),
    st.floats(allow_nan=True).map(repr),
    st.integers(min_value=-1000, max_value=100000).map(str),
)

#: Sentinela indicando "o modelo de referência espera o valor padrão".
DEFAULT = object()


def _model_threshold(raw: str) -> Any:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT
    if not 0.0 <= value <= 1.0:
        return DEFAULT
    return value


def _model_variant(raw: str) -> Any:
    return raw if raw in config.VALID_MODEL_VARIANTS else DEFAULT


def _model_timeout(raw: str) -> Any:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT
    return value if value > 0 else DEFAULT


def _model_min_chars(raw: str) -> Any:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT
    return value if value >= 0 else DEFAULT


def _model_language(raw: str) -> Any:
    return raw if raw.strip() else DEFAULT


@dataclass(frozen=True)
class ReaderSpec:
    """Descreve um leitor total: variável, padrão, domínio e modelo de referência."""

    env_name: str
    reader: Callable[[], Any]
    default: Any
    expected_type: type
    in_domain: Callable[[Any], bool]
    model: Callable[[str], Any]

    def __str__(self) -> str:  # pragma: no cover - apenas id do parametrize
        return self.env_name


READER_SPECS = [
    ReaderSpec(
        env_name=config.ENV_SAFETY_THRESHOLD,
        reader=config.get_safety_threshold,
        default=config.DEFAULT_SAFETY_THRESHOLD,
        expected_type=float,
        in_domain=lambda v: 0.0 <= v <= 1.0,
        model=_model_threshold,
    ),
    ReaderSpec(
        env_name=config.ENV_SAFETY_MODEL_VARIANT,
        reader=config.get_safety_model_variant,
        default=config.DEFAULT_SAFETY_MODEL_VARIANT,
        expected_type=str,
        in_domain=lambda v: v in config.VALID_MODEL_VARIANTS,
        model=_model_variant,
    ),
    ReaderSpec(
        env_name=config.ENV_SAFETY_TIMEOUT_MS,
        reader=config.get_safety_timeout_ms,
        default=config.DEFAULT_SAFETY_TIMEOUT_MS,
        expected_type=int,
        in_domain=lambda v: v > 0,
        model=_model_timeout,
    ),
    ReaderSpec(
        env_name=config.ENV_OCR_DOCUMENT_MIN_CHARS,
        reader=config.get_ocr_document_min_chars,
        default=config.DEFAULT_OCR_DOCUMENT_MIN_CHARS,
        expected_type=int,
        in_domain=lambda v: v >= 0,
        model=_model_min_chars,
    ),
    ReaderSpec(
        env_name=config.ENV_OCR_LANGUAGE,
        reader=config.get_ocr_language,
        default=config.DEFAULT_OCR_LANGUAGE,
        expected_type=str,
        in_domain=lambda v: bool(v.strip()),
        model=_model_language,
    ),
]


@contextmanager
def _env(name: str, raw: str | None):
    """
    Aplica `raw` à variável `name` (ou a remove quando `raw is None`).

    Usa `pytest.MonkeyPatch` diretamente, em vez da fixture `monkeypatch`, para
    não disparar o health check de fixture de escopo de função do Hypothesis.
    """
    patch = pytest.MonkeyPatch()
    try:
        if raw is None:
            patch.delenv(name, raising=False)
        else:
            patch.setenv(name, raw)
        yield
    finally:
        patch.undo()


def _config_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == CONFIG_LOGGER and record.levelno == logging.WARNING
    ]


@pytest.mark.parametrize("spec", READER_SPECS, ids=str)
@given(raw=env_values)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_config_reading_is_total(
    spec: ReaderSpec, raw: str | None, caplog: pytest.LogCaptureFixture
):
    """
    Property 21: A leitura de configuração é total

    Para qualquer conteúdo de ambiente (inclusive ausência), o leitor devolve um
    valor do tipo declarado e dentro do domínio, sem exceção. Valor ausente ou
    fora do domínio devolve exatamente o padrão documentado com um registro
    `WARNING`; valor válido é devolvido sem aviso.

    Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7
    """
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER), _env(
        spec.env_name, raw
    ):
        value = spec.reader()

    # Totalidade: tipo declarado e domínio válido para qualquer entrada.
    assert type(value) is spec.expected_type, (
        f"{spec.env_name}={raw!r}: esperado {spec.expected_type.__name__}, "
        f"obtido {type(value).__name__} ({value!r})"
    )
    assert spec.in_domain(value), (
        f"{spec.env_name}={raw!r}: valor {value!r} fora do domínio válido"
    )

    expected = spec.default if raw is None else spec.model(raw)
    warnings = _config_warnings(caplog)

    if expected is DEFAULT or raw is None:
        assert value == spec.default, (
            f"{spec.env_name}={raw!r}: esperado o padrão {spec.default!r}, "
            f"obtido {value!r}"
        )
        assert len(warnings) == 1, (
            f"{spec.env_name}={raw!r}: esperado exatamente 1 aviso WARNING ao "
            f"aplicar o padrão, obtido {len(warnings)}: "
            f"{[record.getMessage() for record in warnings]}"
        )
        assert spec.env_name in warnings[0].getMessage(), (
            f"{spec.env_name}={raw!r}: aviso sem o nome da variável: "
            f"{warnings[0].getMessage()!r}"
        )
    else:
        assert value == expected, (
            f"{spec.env_name}={raw!r}: esperado o valor lido {expected!r}, "
            f"obtido {value!r}"
        )
        assert warnings == [], (
            f"{spec.env_name}={raw!r}: valor válido não deve gerar aviso, "
            f"obtido {[record.getMessage() for record in warnings]}"
        )
