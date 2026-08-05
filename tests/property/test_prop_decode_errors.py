# Feature: image-moderation, Property 18: Entradas indecodificáveis produzem `ValueError` informativo

"""
Property 18: Entradas indecodificáveis produzem `ValueError` informativo

Com `is_available` verdadeiro:

- para qualquer sequência de bytes que não decodifique como imagem JPEG, PNG ou
  WebP — incluindo `b""` —, `SafetyService.classify()` levanta `ValueError` com
  mensagem que indica falha de decodificação;
- para qualquer caminho em uma das quatro classes inválidas (string vazia,
  arquivo inexistente, arquivo de 0 bytes, conteúdo indecodificável),
  `OcrService.extract_text()` levanta `ValueError` com mensagem que indica a
  falha de leitura/decodificação e inclui o caminho informado.

`ValueError` é exigido de forma estrita: `pytest.raises(ValueError)` não captura
o `RuntimeError` de indisponibilidade nem o `OSError`/`UnidentifiedImageError`
cru do PIL, então um erro não traduzido reprova a propriedade.

Validates: Requirements 3.14, 5.7

Nenhum modelo real é carregado: `hf_hub_download`/`ort` e
`pytesseract`/`get_ocr_language` são substituídos no namespace do módulo de cada
serviço apenas durante `load_model()`. Os arquivos temporários são criados no
corpo do teste (e não via a fixture `tmp_path`, de escopo de função) para não
disparar o health check de fixtures do Hypothesis.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.services import ocr_service as ocr_module
from app.services import safety_service as safety_module
from app.services.ocr_service import OcrService
from app.services.safety_service import SafetyService

# --- estratégias do design (Testing Strategy) ---------------------------------

invalid_image_bytes = st.binary(min_size=0, max_size=64).filter(
    lambda b: not (
        b[:3] == b"\xFF\xD8\xFF"
        or b[:8] == b"\x89PNG\r\n\x1a\n"
        or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")
    )
)  # inclui b""

#: Mesma estratégia sem o caso vazio: o arquivo de 0 bytes é uma classe de
#: caminho inválido própria, exercitada em teste separado.
nonempty_invalid_image_bytes = invalid_image_bytes.filter(lambda b: len(b) > 0)

#: Nomes de arquivo utilizáveis em qualquer sistema de arquivos POSIX: sem
#: separador, sem byte nulo e sem os nomes reservados "." e "..".
file_names = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="-_."
    ),
    min_size=1,
    max_size=20,
).filter(lambda s: s not in {".", ".."})


# --- construção dos serviços com is_available verdadeiro ----------------------


def make_available_safety_service() -> SafetyService:
    """
    SafetyService com `is_available` verdadeiro, sem baixar nem abrir modelo.

    `load_model()` roda de verdade — é ele que publica o estado que faz
    `is_available` retornar `True` —, mas contra colaboradores substituídos.
    """
    service = SafetyService()

    fake_ort = MagicMock()
    input_meta = MagicMock()
    input_meta.name = "input"
    fake_ort.InferenceSession.return_value.get_inputs.return_value = [input_meta]

    with patch.object(
        safety_module, "hf_hub_download", return_value="/nao/existe/modelo.onnx"
    ), patch.object(safety_module, "ort", fake_ort):
        service.load_model()

    assert service.is_available, "Pré-condição: is_available deveria ser True"
    return service


def make_available_ocr_service(language: str = "por") -> OcrService:
    """OcrService com `is_available` verdadeiro, sem binário real do Tesseract."""
    service = OcrService()

    fake_pytesseract = MagicMock()
    fake_pytesseract.get_tesseract_version.return_value = "5.3.0"
    fake_pytesseract.get_languages.return_value = [language]

    with patch.object(ocr_module, "pytesseract", fake_pytesseract), patch.object(
        ocr_module, "get_ocr_language", lambda: language
    ):
        service.load_model()

    assert service.is_available, "Pré-condição: is_available deveria ser True"
    return service


def assert_indicates_decode_failure(message: str, context: str) -> None:
    """A mensagem indica falha de decodificação, e não um erro genérico."""
    assert "decodificar" in message.lower(), (
        f"Mensagem deveria indicar falha de decodificação, obtida {message!r} "
        f"({context})"
    )


# --- SafetyService.classify() -------------------------------------------------


@given(content=invalid_image_bytes)
@settings(max_examples=100)
def test_safety_classify_rejects_undecodable_bytes(content: bytes) -> None:
    """
    Property 18: Entradas indecodificáveis produzem `ValueError` informativo

    Bytes vazios ou indecodificáveis informados a `classify()` com
    `is_available` verdadeiro produzem `ValueError` indicando falha de
    decodificação, sem categoria de retorno.

    Validates: Requirements 3.14
    """
    service = make_available_safety_service()

    with pytest.raises(ValueError) as excinfo:
        service.classify(content)

    assert_indicates_decode_failure(str(excinfo.value), f"len(bytes)={len(content)}")


# --- OcrService.extract_text(): as quatro classes de caminho inválido ---------


def test_ocr_extract_text_rejects_empty_path() -> None:
    """
    Property 18: Entradas indecodificáveis produzem `ValueError` informativo

    Classe 1/4: caminho vazio. O caminho informado aparece na mensagem em forma
    de `repr`, já que a string vazia é invisível quando interpolada crua.

    Validates: Requirements 5.7
    """
    service = make_available_ocr_service()

    with pytest.raises(ValueError) as excinfo:
        service.extract_text("")

    message = str(excinfo.value)
    assert "''" in message, (
        f"Mensagem deveria conter o caminho vazio informado, obtida {message!r}"
    )
    assert "ocr" in message.lower(), (
        f"Mensagem deveria indicar a falha de leitura para OCR, obtida {message!r}"
    )


@given(name=file_names)
@settings(max_examples=100)
def test_ocr_extract_text_rejects_nonexistent_path(name: str) -> None:
    """
    Property 18: Entradas indecodificáveis produzem `ValueError` informativo

    Classe 2/4: caminho inexistente. A mensagem inclui o caminho informado.

    Validates: Requirements 5.7
    """
    service = make_available_ocr_service()

    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = str(Path(tmpdir) / name)
        assert not Path(image_path).exists(), "Pré-condição: caminho inexistente"

        with pytest.raises(ValueError) as excinfo:
            service.extract_text(image_path)

    message = str(excinfo.value)
    assert image_path in message, (
        f"Mensagem deveria conter o caminho informado {image_path!r}, obtida "
        f"{message!r}"
    )
    assert "ocr" in message.lower(), (
        f"Mensagem deveria indicar a falha de leitura para OCR, obtida {message!r}"
    )


@given(name=file_names)
@settings(max_examples=100)
def test_ocr_extract_text_rejects_zero_byte_file(name: str) -> None:
    """
    Property 18: Entradas indecodificáveis produzem `ValueError` informativo

    Classe 3/4: arquivo existente com 0 bytes.

    Validates: Requirements 5.7
    """
    service = make_available_ocr_service()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / name
        path.write_bytes(b"")
        image_path = str(path)
        assert path.stat().st_size == 0, "Pré-condição: arquivo de 0 bytes"

        with pytest.raises(ValueError) as excinfo:
            service.extract_text(image_path)

    message = str(excinfo.value)
    assert image_path in message, (
        f"Mensagem deveria conter o caminho informado {image_path!r}, obtida "
        f"{message!r}"
    )
    assert_indicates_decode_failure(message, f"arquivo de 0 bytes em {image_path!r}")


@given(content=nonempty_invalid_image_bytes)
@settings(max_examples=100)
def test_ocr_extract_text_rejects_undecodable_content(content: bytes) -> None:
    """
    Property 18: Entradas indecodificáveis produzem `ValueError` informativo

    Classe 4/4: arquivo cujo conteúdo não decodifica como JPEG, PNG ou WebP.

    Validates: Requirements 5.7
    """
    service = make_available_ocr_service()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "entrada.png"
        path.write_bytes(content)
        image_path = str(path)

        with pytest.raises(ValueError) as excinfo:
            service.extract_text(image_path)

    message = str(excinfo.value)
    assert image_path in message, (
        f"Mensagem deveria conter o caminho informado {image_path!r}, obtida "
        f"{message!r}"
    )
    assert_indicates_decode_failure(
        message, f"conteúdo indecodificável de {len(content)} bytes"
    )
