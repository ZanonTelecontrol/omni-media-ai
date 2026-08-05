"""
Testes unitários para app/services/ocr_service.py

Cobre:
  - extract_text(): imagem sem nenhum caractere reconhecível resulta em string
    de comprimento zero, sem exceção (R5.2)
  - O módulo não importa nenhum símbolo de fastapi nem de starlette (R5.9)
  - O idioma do reconhecimento vem de OCR_LANGUAGE, com padrão "por" e com o
    código customizado repassado exatamente como configurado (R8.8)
  - load_model(): idioma sem traineddata instalado levanta RuntimeError e
    mantém is_available False (R5.5)

Nenhum binário do Tesseract é invocado: `pytesseract` e `get_ocr_language` são
substituídos no namespace de app.services.ocr_service. As imagens usadas são
arquivos PNG reais escritos em tmp_path, de modo que a abertura via PIL dentro
de extract_text() exercita o caminho real de decodificação.

Requirements: 5.2, 5.9, 8.8
"""

import ast
import inspect
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.services import ocr_service as ocr_module
from app.services.ocr_service import OcrService

# ---------------------------------------------------------------------------
# Patch targets — sempre no namespace do módulo sob teste
# ---------------------------------------------------------------------------

_PATCH_PYTESSERACT = "app.services.ocr_service.pytesseract"
_PATCH_LANGUAGE = "app.services.ocr_service.get_ocr_language"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pytesseract_stub(
    text: str = "",
    languages: tuple[str, ...] = ("por", "eng"),
    version: str = "5.3.0",
) -> MagicMock:
    """
    Substituto do módulo `pytesseract`: binário presente na versão informada,
    `languages` como traineddata instalado e `image_to_string` devolvendo
    exatamente `text`.
    """
    stub = MagicMock(name="pytesseract")
    stub.get_tesseract_version.return_value = version
    stub.get_languages.return_value = list(languages)
    stub.image_to_string.return_value = text
    return stub


def _loaded_service(
    text: str = "",
    languages: tuple[str, ...] = ("por", "eng"),
    language: str = "por",
) -> tuple[OcrService, MagicMock]:
    """
    Devolve `(service, pytesseract_stub)` com `load_model()` já concluído sobre
    o duble — `is_available` é True e nenhum binário real foi invocado.
    """
    stub = _make_pytesseract_stub(text, languages)

    service = OcrService()
    with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value=language):
        service.load_model()

    return service, stub


@pytest.fixture
def blank_png(tmp_path) -> str:
    """Caminho de um PNG branco real, sem nenhum caractere desenhado."""
    path = tmp_path / "imagem_branca.png"
    Image.new("RGB", (120, 60), "white").save(path)
    return str(path)


# ---------------------------------------------------------------------------
# R5.2 — imagem sem caractere reconhecível resulta em string vazia
# ---------------------------------------------------------------------------


class TestExtractTextOnBlankImage:
    def test_blank_image_returns_empty_string(self, blank_png):
        """
        Uma imagem em branco não produz exceção: o retorno é a string vazia
        devolvida pelo motor.
        Requirements: 5.2
        """
        service, stub = _loaded_service(text="")

        with patch(_PATCH_PYTESSERACT, stub):
            texto = service.extract_text(blank_png)

        assert texto == ""
        assert len(texto) == 0

    def test_blank_image_result_is_str(self, blank_png):
        """
        O retorno é `str`, e não None: o chamador pode contar caracteres sem
        checagem de tipo.
        Requirements: 5.2
        """
        service, stub = _loaded_service(text="")

        with patch(_PATCH_PYTESSERACT, stub):
            texto = service.extract_text(blank_png)

        assert isinstance(texto, str)

    def test_blank_image_reaches_the_engine(self, blank_png):
        """
        A string vazia vem do motor de reconhecimento, e não de um atalho que
        pula o OCR quando a imagem parece vazia.
        Requirements: 5.2
        """
        service, stub = _loaded_service(text="")

        with patch(_PATCH_PYTESSERACT, stub):
            service.extract_text(blank_png)

        stub.image_to_string.assert_called_once()

    def test_whitespace_only_engine_output_is_returned_verbatim(self, blank_png):
        """
        Motor devolvendo apenas espaços e quebras de linha é repassado tal como
        veio: nem `strip()`, nem normalização para string vazia.
        Requirements: 5.2
        """
        service, stub = _loaded_service(text="\n \t\n")

        with patch(_PATCH_PYTESSERACT, stub):
            texto = service.extract_text(blank_png)

        assert texto == "\n \t\n"

    def test_blank_image_file_is_preserved(self, blank_png):
        """
        A extração é somente leitura: o arquivo em branco continua no lugar e
        com o mesmo conteúdo depois da invocação.
        Requirements: 5.2
        """
        from pathlib import Path

        antes = Path(blank_png).read_bytes()
        service, stub = _loaded_service(text="")

        with patch(_PATCH_PYTESSERACT, stub):
            service.extract_text(blank_png)

        assert Path(blank_png).read_bytes() == antes


# ---------------------------------------------------------------------------
# R5.9 — nenhum símbolo de fastapi ou starlette é importado
# ---------------------------------------------------------------------------


class TestNoFrameworkImports:
    FORBIDDEN = ("fastapi", "starlette")

    def _imported_roots(self) -> set[str]:
        """
        Conjunto de pacotes raiz importados pelo módulo, extraídos da árvore
        sintática do arquivo-fonte — comentários e docstrings não contam.
        """
        source = inspect.getsource(ocr_module)
        roots: set[str] = set()

        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots.add(node.module.split(".")[0])

        return roots

    @pytest.mark.parametrize("package", FORBIDDEN)
    def test_module_does_not_import_web_framework(self, package):
        """
        ocr_service.py não importa fastapi nem starlette: o serviço não conhece
        HTTP.
        Requirements: 5.9
        """
        roots = self._imported_roots()

        assert package not in roots, (
            f"app/services/ocr_service.py não deve importar '{package}'. "
            f"Imports encontrados: {sorted(roots)}"
        )

    def test_ast_check_actually_sees_the_imports(self):
        """
        Guarda do teste anterior: a extração por AST enxerga os imports reais do
        módulo, então a ausência de fastapi/starlette é informativa.
        Requirements: 5.9
        """
        roots = self._imported_roots()

        assert {"pytesseract", "PIL", "app", "logging", "pathlib"} <= roots


# ---------------------------------------------------------------------------
# R8.8 — o idioma vem de OCR_LANGUAGE, com padrão "por"
# ---------------------------------------------------------------------------


class TestOcrLanguageConfiguration:
    def test_default_language_is_por_when_env_absent(self, monkeypatch, blank_png):
        """
        Sem OCR_LANGUAGE no ambiente, o reconhecimento é solicitado com
        `lang="por"`.
        Requirements: 8.8
        """
        monkeypatch.delenv("OCR_LANGUAGE", raising=False)
        stub = _make_pytesseract_stub(languages=("por", "eng"))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub):
            service.load_model()
            service.extract_text(blank_png)

        assert service._language == "por"
        assert stub.image_to_string.call_args.kwargs["lang"] == "por"

    def test_custom_language_from_env_is_used(self, monkeypatch, blank_png):
        """
        Com OCR_LANGUAGE configurado, o código é repassado exatamente como veio
        do ambiente, tanto na verificação do traineddata quanto no
        reconhecimento.
        Requirements: 8.8
        """
        monkeypatch.setenv("OCR_LANGUAGE", "eng")
        stub = _make_pytesseract_stub(languages=("por", "eng"))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub):
            service.load_model()
            service.extract_text(blank_png)

        assert service._language == "eng"
        assert stub.image_to_string.call_args.kwargs["lang"] == "eng"

    @pytest.mark.parametrize("language", ["por", "eng", "spa", "por+eng"])
    def test_configured_language_reaches_the_engine(self, language, blank_png):
        """
        Qualquer código de idioma devolvido pela configuração é o usado no
        reconhecimento, sem substituição por um padrão interno.
        Requirements: 8.8
        """
        service, stub = _loaded_service(languages=(language,), language=language)

        with patch(_PATCH_PYTESSERACT, stub):
            service.extract_text(blank_png)

        assert stub.image_to_string.call_args.kwargs["lang"] == language

    def test_language_is_read_at_load_time_not_at_import(self):
        """
        A configuração é resolvida dentro de load_model(): instanciar o serviço
        não consulta o ambiente.
        Requirements: 8.8
        """
        stub = _make_pytesseract_stub()
        language_reader = MagicMock(return_value="por")

        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, language_reader):
            service = OcrService()
            language_reader.assert_not_called()

            service.load_model()

            language_reader.assert_called_once()

    def test_language_is_not_reread_on_idempotent_load(self):
        """
        Com o OCR já verificado, uma nova chamada de load_model() não troca o
        idioma em uso, mesmo que a configuração mude.
        Requirements: 8.8
        """
        service, stub = _loaded_service(language="por")

        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="eng"):
            service.load_model()

        assert service._language == "por"
        stub.get_tesseract_version.assert_called_once()


# ---------------------------------------------------------------------------
# R5.5 — idioma sem traineddata instalado falha no load_model()
# ---------------------------------------------------------------------------


class TestLoadModelMissingTraineddata:
    def test_missing_traineddata_raises_runtime_error(self):
        """
        Idioma configurado fora da lista de idiomas instalados levanta
        RuntimeError em load_model().
        Requirements: 5.5, 8.8
        """
        stub = _make_pytesseract_stub(languages=("eng",))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="por"):
            with pytest.raises(RuntimeError):
                service.load_model()

    def test_missing_traineddata_message_names_language_and_cause(self):
        """
        A mensagem inclui o código do idioma ausente e a causa raiz — o
        traineddata não instalado.
        Requirements: 5.5, 8.8
        """
        stub = _make_pytesseract_stub(languages=("eng",))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="por"):
            with pytest.raises(RuntimeError) as exc_info:
                service.load_model()

        mensagem = str(exc_info.value)
        assert "por" in mensagem
        assert "traineddata" in mensagem.lower()

    def test_is_available_stays_false_after_missing_traineddata(self):
        """
        A falha de idioma mantém is_available False: nenhum estado parcial é
        publicado.
        Requirements: 5.5, 8.8
        """
        stub = _make_pytesseract_stub(languages=("eng",))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="por"):
            with pytest.raises(RuntimeError):
                service.load_model()

        assert service.is_available is False

    def test_extract_text_after_failed_load_raises_runtime_error(self, blank_png):
        """
        Depois de um load_model() que falhou por idioma ausente, extract_text()
        levanta RuntimeError em vez de reconhecer com um idioma indefinido.
        Requirements: 5.5, 8.8
        """
        stub = _make_pytesseract_stub(languages=("eng",))

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="por"):
            with pytest.raises(RuntimeError):
                service.load_model()

            with pytest.raises(RuntimeError):
                service.extract_text(blank_png)

        stub.image_to_string.assert_not_called()

    def test_missing_tesseract_binary_raises_runtime_error(self):
        """
        Binário ausente também é RuntimeError, e a listagem de idiomas nem é
        tentada.
        Requirements: 5.5, 8.8
        """
        stub = _make_pytesseract_stub()
        stub.get_tesseract_version.side_effect = OSError("tesseract não encontrado")

        service = OcrService()
        with patch(_PATCH_PYTESSERACT, stub), patch(_PATCH_LANGUAGE, return_value="por"):
            with pytest.raises(RuntimeError):
                service.load_model()

        stub.get_languages.assert_not_called()
        assert service.is_available is False

    def test_load_model_can_succeed_after_traineddata_is_installed(self):
        """
        A falha não é terminal: com o traineddata presente, uma nova invocação
        de load_model() conclui e is_available passa a True.
        Requirements: 5.5, 8.8
        """
        service = OcrService()

        faltando = _make_pytesseract_stub(languages=("eng",))
        with patch(_PATCH_PYTESSERACT, faltando), patch(
            _PATCH_LANGUAGE, return_value="por"
        ):
            with pytest.raises(RuntimeError):
                service.load_model()

        instalado = _make_pytesseract_stub(languages=("por", "eng"))
        with patch(_PATCH_PYTESSERACT, instalado), patch(
            _PATCH_LANGUAGE, return_value="por"
        ):
            service.load_model()

        assert service.is_available is True
        assert service._language == "por"
