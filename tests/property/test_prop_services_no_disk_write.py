# Feature: image-moderation, Property 17: `classify()` e `extract_text()` não escrevem em disco

"""
Property 17: `classify()` e `extract_text()` não escrevem em disco

Para qualquer sequência de bytes passada a `SafetyService.classify()` — válida
ou indecodificável, incluindo vazia — e para qualquer caminho passado a
`OcrService.extract_text()` — válido ou inválido —, incluindo as invocações que
terminam em exceção, o conjunto de arquivos do diretório de trabalho e do
diretório temporário do sistema permanece inalterado, e o arquivo apontado pelo
caminho informado a `extract_text()` continua existindo com conteúdo byte a byte
idêntico ao anterior à invocação.

Validates: Requirements 3.12, 5.11

Como o teste observa o sistema de arquivos
------------------------------------------
Cada exemplo roda dentro de um *sandbox*: um diretório temporário próprio com
duas raízes, `trabalho/` e `temp/`. O processo faz `chdir` para `trabalho/` e
`tempfile.tempdir` (mais `TMPDIR`/`TEMP`/`TMP`) passa a apontar para `temp/`,
de modo que qualquer gravação por caminho relativo ou pelo diretório temporário
do sistema aterrissa dentro do sandbox e aparece no snapshot. Redirecionar em
vez de inspecionar o `/tmp` real é o que torna a asserção determinística: outros
processos da máquina escrevem em `/tmp` durante a execução da suíte.

O snapshot é recursivo e inclui o hash SHA-256 de cada arquivo, então ele
detecta tanto arquivo criado ou removido quanto conteúdo alterado — inclusive do
arquivo de entrada do OCR.
"""

import hashlib
import os
import tempfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from app.services.ocr_service import OcrService
from app.services.safety_service import SafetyService, VALID_CATEGORIES

# --- estratégias do design (Testing Strategy) ---------------------------------

jpeg_bytes = st.binary(min_size=10, max_size=200).map(lambda b: b"\xFF\xD8\xFF" + b)
png_bytes = st.binary(min_size=10, max_size=200).map(lambda b: b"\x89PNG\r\n\x1a\n" + b)
webp_bytes = st.binary(min_size=4, max_size=200).map(
    lambda b: b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b
)
valid_image_bytes = st.one_of(jpeg_bytes, png_bytes, webp_bytes)

invalid_image_bytes = st.binary(min_size=0, max_size=64).filter(
    lambda b: not (
        b[:3] == b"\xFF\xD8\xFF"
        or b[:8] == b"\x89PNG\r\n\x1a\n"
        or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")
    )
)  # inclui b""


def _encode_image(width: int, height: int, color: tuple[int, int, int], fmt: str) -> bytes:
    """Codifica uma imagem real em memória — nada toca o disco aqui."""
    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format=fmt)
    return buffer.getvalue()


#: Imagens que efetivamente decodificam, para que o caminho de sucesso de
#: `classify()`/`extract_text()` também seja exercitado, e não apenas os
#: caminhos de erro dos bytes sintéticos acima.
decodable_image_bytes = st.builds(
    _encode_image,
    width=st.integers(min_value=1, max_value=24),
    height=st.integers(min_value=1, max_value=24),
    color=st.tuples(
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=0, max_value=255),
    ),
    fmt=st.sampled_from(["PNG", "JPEG", "WEBP"]),
)

any_image_bytes = st.one_of(
    decodable_image_bytes, valid_image_bytes, invalid_image_bytes
)

PATH_CASES = ("valido", "string_vazia", "inexistente", "zero_bytes", "indecodificavel")

# --- sandbox e snapshot -------------------------------------------------------


@contextmanager
def sandbox():
    """
    Isola o diretório de trabalho e o diretório temporário do sistema em um
    diretório descartável, restaurando ambos ao final.
    """
    original_cwd = os.getcwd()
    original_tempdir = tempfile.tempdir
    original_env = {name: os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")}

    with tempfile.TemporaryDirectory(prefix="p17-") as base:
        work = Path(base) / "trabalho"
        temp = Path(base) / "temp"
        work.mkdir()
        temp.mkdir()
        try:
            os.chdir(work)
            tempfile.tempdir = str(temp)
            for name in original_env:
                os.environ[name] = str(temp)
            yield work, temp
        finally:
            os.chdir(original_cwd)
            tempfile.tempdir = original_tempdir
            for name, value in original_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def snapshot(*roots: Path) -> dict[str, str]:
    """
    Mapeia cada caminho relativo sob `roots` para `"<dir>"` ou para o hash
    SHA-256 do conteúdo do arquivo.
    """
    entries: dict[str, str] = {}
    for root in roots:
        for path in sorted(root.rglob("*")):
            key = f"{root.name}/{path.relative_to(root)}"
            if path.is_dir():
                entries[key] = "<dir>"
            else:
                entries[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return entries


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- montagem dos serviços sem carregar modelo real ---------------------------


class FakeOnnxSession:
    """Sessão ONNX de mentira: devolve probabilidades fixas sem tocar o disco."""

    def __init__(self) -> None:
        self.run_count = 0

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, output_names, feed):
        self.run_count += 1
        # Ordem dos labels do artefato: ("NSFL", "NSFW", "SFW").
        return [np.array([[0.05, 0.15, 0.80]], dtype=np.float32)]


@contextmanager
def loaded_safety_service():
    """
    `SafetyService` com `is_available` verdadeiro, apoiado numa sessão falsa:
    `hf_hub_download` e `ort.InferenceSession` são substituídos no namespace do
    módulo, então nenhum artefato é baixado nem lido do disco.
    """
    with patch("app.services.safety_service.hf_hub_download", return_value="modelo.onnx"), \
        patch(
            "app.services.safety_service.ort.InferenceSession",
            return_value=FakeOnnxSession(),
        ), \
        patch("app.services.safety_service.ort.SessionOptions", MagicMock()):
        service = SafetyService()
        service.load_model()
        assert service.is_available
        yield service


@contextmanager
def loaded_ocr_service(engine_text: str):
    """
    `OcrService` com `is_available` verdadeiro e o motor de reconhecimento
    substituído: `image_to_string` devolve `engine_text` sem executar o binário.
    """
    fake_pytesseract = MagicMock()
    fake_pytesseract.get_tesseract_version.return_value = "5.3.0"
    fake_pytesseract.get_languages.return_value = ["por", "eng"]
    fake_pytesseract.image_to_string.return_value = engine_text

    with patch("app.services.ocr_service.pytesseract", fake_pytesseract), patch(
        "app.services.ocr_service.get_ocr_language", return_value="por"
    ):
        service = OcrService()
        service.load_model()
        assert service.is_available
        yield service


# --- propriedade --------------------------------------------------------------


@given(image_bytes=any_image_bytes)
@settings(max_examples=100, deadline=None)
def test_classify_never_writes_to_disk(image_bytes: bytes):
    """
    Property 17: `classify()` e `extract_text()` não escrevem em disco

    `SafetyService.classify()` deixa o diretório de trabalho e o diretório
    temporário do sistema exatamente como estavam, tanto quando os bytes
    decodificam quanto quando a invocação termina em `ValueError` — incluindo
    bytes vazios.

    Validates: Requirements 3.12
    """
    with sandbox() as (work, temp), loaded_safety_service() as service:
        # Um arquivo pré-existente em cada raiz: o snapshot precisa distinguir
        # "nada mudou" de "diretório vazio antes e depois".
        (work / "preexistente.txt").write_bytes(b"conteudo")
        (temp / "preexistente.txt").write_bytes(b"conteudo")

        before = snapshot(work, temp)

        raised: Exception | None = None
        try:
            result = service.classify(image_bytes)
        except Exception as exc:  # noqa: BLE001 — a classe é asseverada abaixo
            raised = exc
        else:
            category, score = result
            assert category in VALID_CATEGORIES

        after = snapshot(work, temp)

        assert after == before, (
            "classify() alterou o sistema de arquivos para "
            f"{len(image_bytes)} bytes (exceção={raised!r}). "
            f"Diferenças: antes={_diff(before, after)}, depois={_diff(after, before)}"
        )
        assert raised is None or isinstance(raised, ValueError), (
            f"Exceção inesperada de classify(): {raised!r} para "
            f"{len(image_bytes)} bytes"
        )


@given(
    case=st.sampled_from(PATH_CASES),
    image_bytes=decodable_image_bytes,
    garbage=st.one_of(invalid_image_bytes, valid_image_bytes),
    engine_text=st.text(max_size=40),
)
@settings(max_examples=100, deadline=None)
def test_extract_text_never_writes_to_disk_and_preserves_input(
    case: str, image_bytes: bytes, garbage: bytes, engine_text: str
):
    """
    Property 17: `classify()` e `extract_text()` não escrevem em disco

    `OcrService.extract_text()` não cria, altera, move nem remove arquivo algum:
    o snapshot das duas raízes é idêntico antes e depois, e o arquivo de entrada
    continua existindo com o mesmo hash — nos caminhos de sucesso e nos quatro
    caminhos de caminho inválido.

    Validates: Requirements 5.11
    """
    with sandbox() as (work, temp), loaded_ocr_service(engine_text) as service:
        entrada = work / "entrada"
        entrada.mkdir()
        (work / "preexistente.txt").write_bytes(b"conteudo")
        (temp / "preexistente.txt").write_bytes(b"conteudo")

        target: Path | None = None
        if case == "valido":
            target = entrada / "imagem.bin"
            target.write_bytes(image_bytes)
            image_path = str(target)
        elif case == "indecodificavel":
            target = entrada / "lixo.bin"
            target.write_bytes(garbage)
            image_path = str(target)
        elif case == "zero_bytes":
            target = entrada / "vazio.bin"
            target.write_bytes(b"")
            image_path = str(target)
        elif case == "inexistente":
            image_path = str(entrada / "nao_existe.bin")
        else:  # string_vazia
            image_path = ""

        before = snapshot(work, temp)
        hash_before = sha256_of(target) if target is not None else None

        raised: Exception | None = None
        try:
            texto = service.extract_text(image_path)
        except Exception as exc:  # noqa: BLE001 — a classe é asseverada abaixo
            raised = exc
        else:
            assert texto == engine_text

        after = snapshot(work, temp)

        assert after == before, (
            f"extract_text() alterou o sistema de arquivos no caso {case!r} "
            f"(exceção={raised!r}). Diferenças: antes={_diff(before, after)}, "
            f"depois={_diff(after, before)}"
        )
        if target is not None:
            assert target.is_file(), (
                f"O arquivo de entrada deixou de existir no caso {case!r} "
                f"(exceção={raised!r})"
            )
            assert sha256_of(target) == hash_before, (
                f"O conteúdo do arquivo de entrada mudou no caso {case!r} "
                f"(exceção={raised!r})"
            )

        if case == "valido":
            assert raised is None, (
                f"Caminho válido não deveria falhar, obtido {raised!r}"
            )
        elif case == "indecodificavel":
            # Bytes sintéticos com magic bytes válidos podem, em teoria,
            # decodificar; o que a propriedade exige é que nada além de
            # ValueError escape.
            assert raised is None or isinstance(raised, ValueError), (
                f"Exceção inesperada no caso {case!r}: {raised!r}"
            )
        else:
            assert isinstance(raised, ValueError), (
                f"Esperado ValueError no caso {case!r}, obtido {raised!r}"
            )


def _diff(a: dict[str, str], b: dict[str, str]) -> dict[str, str]:
    """Entradas presentes em `a` com valor diferente do de `b`."""
    return {key: value for key, value in a.items() if b.get(key) != value}
