# Feature: image-moderation, Property 20: O OCR preserva o Unicode reconhecido e usa o idioma configurado

"""
Property 20: O OCR preserva o Unicode reconhecido e usa o idioma configurado

Para qualquer string devolvida pelo motor de reconhecimento e qualquer código de
idioma configurado em `OCR_LANGUAGE`, `OcrService.extract_text()`:

- retorna a string **exatamente** como veio do motor — sem `strip()`, sem
  truncamento e sem converter os caracteres acentuados e o cedilha do PT-BR para
  equivalentes ASCII;
- repassa a `pytesseract.image_to_string` o argumento `lang` exatamente igual ao
  valor resolvido por `get_ocr_language()`, em uma única invocação.

Validates: Requirements 5.1, 5.3

O motor é substituído por um duplo que registra as invocações, porém o caminho
informado é um arquivo PNG real em disco: a validação de caminho de
`extract_text()` (não vazio, existe, tamanho > 0) e a abertura via PIL não são
mockadas, de forma que a propriedade vale sobre o fluxo completo do método.

O arquivo temporário é criado com `tempfile` dentro do corpo do teste, e não com
a fixture `tmp_path`: fixtures de escopo de função combinadas com `@given` são
reutilizadas entre exemplos e disparam o health check do Hypothesis.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from app.services import ocr_service as ocr_module
from app.services.ocr_service import OcrService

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

#: Caracteres cuja preservação o R5.3 exige explicitamente.
PTBR_ACCENTED = "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ"

#: Texto que contém, com certeza, ao menos um caractere acentuado do PT-BR.
accented_text = st.tuples(
    ocr_text, st.text(alphabet=PTBR_ACCENTED, min_size=1, max_size=30), ocr_text
).map(lambda parts: "".join(parts))

#: Códigos de idioma arbitrários no formato aceito pelo Tesseract (`por`,
#: `por+eng`, códigos desconhecidos), mais valores realistas.
ocr_language = st.one_of(
    st.sampled_from(["por", "eng", "spa", "por+eng", "osd", "Por"]),
    st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+_-",
        min_size=1,
        max_size=12,
    ),
)


class _FakeTesseract:
    """
    Duplo do módulo `pytesseract` que registra cada invocação de
    `image_to_string` como `(imagem, lang)` e devolve o texto configurado.
    """

    def __init__(self, text: str, languages: list[str]) -> None:
        self.calls: list[tuple[object, object]] = []
        self._text = text
        self._languages = languages

    def get_tesseract_version(self):
        return "5.3.0"

    def get_languages(self, *args, **kwargs) -> list[str]:
        return list(self._languages)

    def image_to_string(self, image, lang=None, **kwargs) -> str:
        self.calls.append((image, lang))
        return self._text


def _write_png(directory: str) -> str:
    """Grava um PNG branco mínimo e devolve o caminho como string."""
    path = Path(directory) / "entrada.png"
    Image.new("RGB", (8, 8), color="white").save(path, format="PNG")
    return str(path)


def _run_extract_text(engine_text: str, language: str) -> tuple[str, _FakeTesseract]:
    """
    Executa o ciclo completo (`load_model()` + `extract_text()`) com o motor
    substituído e `OCR_LANGUAGE` apontando para `language`.
    """
    fake = _FakeTesseract(engine_text, [language])
    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = _write_png(tmpdir)
        with patch.object(ocr_module, "pytesseract", fake), patch.dict(
            os.environ, {"OCR_LANGUAGE": language}, clear=False
        ):
            service = OcrService()
            service.load_model()
            assert service.is_available is True
            result = service.extract_text(image_path)
    return result, fake


@given(engine_text=ocr_text, language=ocr_language)
@settings(max_examples=100)
def test_extract_text_returns_engine_string_verbatim(engine_text: str, language: str):
    """
    Property 20: O OCR preserva o Unicode reconhecido e usa o idioma configurado

    A string devolvida é idêntica à do motor (sem strip, sem truncamento, sem
    conversão para ASCII) e `lang` é exatamente o idioma configurado, em uma
    única invocação de `image_to_string`.

    Validates: Requirements 5.1, 5.3
    """
    result, fake = _run_extract_text(engine_text, language)

    assert isinstance(result, str), f"Esperado str, obtido {type(result)!r}"
    assert result == engine_text, (
        "A string do motor foi transformada: esperado "
        f"{engine_text!r}, obtido {result!r}"
    )
    assert len(result) == len(engine_text), (
        f"Comprimento alterado: esperado {len(engine_text)}, obtido {len(result)} "
        f"(engine_text={engine_text!r}, result={result!r})"
    )

    assert len(fake.calls) == 1, (
        f"image_to_string deveria ser invocado exatamente uma vez, obtido "
        f"{len(fake.calls)} invocações"
    )
    _, passed_lang = fake.calls[0]
    assert passed_lang == language, (
        f"lang repassado ao motor deveria ser {language!r}, obtido {passed_lang!r}"
    )


@given(engine_text=accented_text, language=ocr_language)
@settings(max_examples=100)
def test_extract_text_preserves_ptbr_accented_characters(
    engine_text: str, language: str
):
    """
    Property 20: O OCR preserva o Unicode reconhecido e usa o idioma configurado

    Cada caractere acentuado e o cedilha do PT-BR sobrevivem intactos, na mesma
    quantidade, sem substituição por equivalente ASCII.

    Validates: Requirements 5.1, 5.3
    """
    result, fake = _run_extract_text(engine_text, language)

    assert result == engine_text, (
        f"Acentuação alterada: esperado {engine_text!r}, obtido {result!r}"
    )
    for char in PTBR_ACCENTED:
        assert result.count(char) == engine_text.count(char), (
            f"Contagem de {char!r} alterada: esperado "
            f"{engine_text.count(char)}, obtido {result.count(char)} "
            f"(result={result!r})"
        )
    assert fake.calls[0][1] == language, (
        f"lang repassado ao motor deveria ser {language!r}, obtido "
        f"{fake.calls[0][1]!r}"
    )
