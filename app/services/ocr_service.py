"""
OcrService — reconhecimento de texto em imagem via Tesseract (Requirement 5).

Este módulo não importa nenhum símbolo de `fastapi` ou `starlette` (R5.9): ele é
consumido pelo AnalysisRouter, mas não conhece HTTP.

O motor de reconhecimento é um binário externo (`tesseract`) acessado por
`pytesseract`, e não um modelo carregado no processo. Por isso `load_model()` não
"carrega" nada em memória: ele **verifica** que o binário existe e que o
`traineddata` do idioma configurado está instalado. A verificação acontece no
startup, e não na primeira requisição, para que a Application não suba com o OCR
quebrado (R5.5).
"""

import logging
from pathlib import Path

import pytesseract
from PIL import Image

from app.utils.config import get_ocr_language

logger = logging.getLogger(__name__)


class OcrService:
    """
    Serviço de OCR, mantido em instância única por todo o ciclo de vida da
    Application (R5.4).

    O estado é exclusivamente o da verificação de disponibilidade: nenhum campo
    é derivado de uma invocação de `extract_text()` (R5.4).
    """

    def __init__(self) -> None:
        self._available: bool = False
        self._language: str | None = None

    def load_model(self) -> None:
        """
        Verifica a disponibilidade do motor de OCR e do idioma configurado:
          1. pytesseract.get_tesseract_version()  → binário presente
          2. OCR_LANGUAGE ∈ pytesseract.get_languages()  → traineddata presente

        Idempotente (R5.10).

        Raises:
            RuntimeError: com a causa raiz — binário ausente, ou idioma sem
                          traineddata instalado (R5.5).
        """
        if self.is_available:
            return

        language = get_ocr_language()
        logger.info("Verificando o motor de OCR para o idioma '%s'...", language)

        try:
            version = pytesseract.get_tesseract_version()
        except Exception as exc:
            logger.exception("Binário do Tesseract indisponível.")
            raise RuntimeError(
                "Falha ao inicializar o OCR: binário do Tesseract indisponível "
                f"({exc}). Instale com 'apt install tesseract-ocr "
                "tesseract-ocr-por'."
            ) from exc

        try:
            languages = pytesseract.get_languages()
        except Exception as exc:
            logger.exception("Não foi possível listar os idiomas do Tesseract.")
            raise RuntimeError(
                "Falha ao inicializar o OCR: não foi possível listar os idiomas "
                f"instalados do Tesseract ({exc})."
            ) from exc

        if language not in languages:
            # Falha explícita no startup em vez de erro na primeira requisição:
            # o traineddata é um pacote de sistema separado do binário.
            logger.error(
                "Idioma de OCR '%s' sem traineddata instalado. Disponíveis: %s",
                language,
                sorted(languages),
            )
            raise RuntimeError(
                f"Falha ao inicializar o OCR: idioma '{language}' sem "
                "traineddata instalado (idiomas disponíveis: "
                f"{sorted(languages)}). Instale o pacote correspondente, por "
                f"exemplo 'apt install tesseract-ocr-{language}'."
            )

        # Publicação do estado só após as duas verificações concluírem:
        # `_available` continua False em qualquer caminho de falha (R5.5, R5.8).
        self._language = language
        self._available = True
        logger.info(
            "OCR disponível (Tesseract %s, idioma '%s').", version, language
        )

    def extract_text(self, image_path: str) -> str:
        """
        Reconhece o texto do arquivo no caminho informado.

        Retorna a string exata do motor: sem `strip()`, sem truncamento e sem
        normalizar a acentuação para ASCII (R5.1, R5.3). Imagem sem nenhum
        caractere reconhecível resulta em string vazia, não em exceção (R5.2).

        Somente leitura: não grava, não altera, não move e não remove o arquivo
        informado, inclusive nos caminhos de erro (R5.11).

        Raises:
            RuntimeError: se is_available é False — ANTES de abrir ou validar o
                          arquivo (R5.6).
            ValueError:   caminho vazio, inexistente, arquivo de 0 bytes ou
                          conteúdo indecodificável; a mensagem inclui o caminho
                          informado e a causa (R5.7).
        """
        # 1. Guarda de disponibilidade antes de qualquer acesso ao caminho: nem
        #    validação, nem `stat`, nem abertura acontecem aqui (R5.6).
        if not self.is_available:
            raise RuntimeError(
                "OcrService indisponível: o motor de OCR não foi verificado com "
                "sucesso. Invoque load_model() sem exceção antes de "
                "extract_text()."
            )

        # 2. Validação do caminho. Cada falha carrega o caminho informado e a
        #    causa na mensagem (R5.7).
        if not image_path:
            raise ValueError(
                "Falha ao ler a imagem para OCR: o caminho informado "
                f"({image_path!r}) está vazio."
            )

        path = Path(image_path)
        try:
            is_file = path.is_file()
            size = path.stat().st_size if is_file else 0
        except OSError as exc:
            raise ValueError(
                f"Falha ao ler a imagem para OCR em '{image_path}': não foi "
                f"possível inspecionar o caminho ({exc})."
            ) from exc

        if not is_file:
            raise ValueError(
                f"Falha ao ler a imagem para OCR em '{image_path}': o caminho "
                "não aponta para um arquivo existente."
            )

        if size == 0:
            raise ValueError(
                f"Falha ao decodificar a imagem para OCR em '{image_path}': o "
                "arquivo tem 0 bytes."
            )

        # 3. Abertura via PIL, e não entrega do caminho ao binário: a mensagem
        #    de erro fica sob nosso controle (o R5.7 exige o caminho) e o handle
        #    é fechado por nós — `load()` força a decodificação dentro do `with`,
        #    de modo que nada mantém o arquivo aberto quando o chamador invocar
        #    `remove_temp_file()`.
        decoded = False
        try:
            with Image.open(image_path) as img:
                img.load()
                decoded = True
                # 4. A string vem do motor e é devolvida tal como veio.
                texto = pytesseract.image_to_string(img, lang=self._language)
        except Exception as exc:
            if decoded:
                # Falha do motor de reconhecimento, não do conteúdo do arquivo:
                # o R5.7 reserva o ValueError para entrada indecodificável.
                raise
            raise ValueError(
                f"Falha ao decodificar a imagem para OCR em '{image_path}': "
                f"conteúdo não reconhecido como imagem JPEG, PNG ou WebP ({exc})."
            ) from exc

        # Log sem o texto reconhecido (R9.x): apenas o comprimento.
        logger.info("OCR concluído: %d caracteres reconhecidos.", len(texto))

        # 5. Retorno exato, sem strip, sem truncar e sem normalizar (R5.1, R5.3).
        return texto

    @property
    def is_available(self) -> bool:
        """True somente após load_model() concluir sem exceção (R5.8)."""
        return self._available
