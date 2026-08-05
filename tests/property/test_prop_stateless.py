# Feature: image-moderation, Property 16: Ausência de estado entre invocações e entre requisições

"""
Property 16: Ausência de estado entre invocações e entre requisições

Para qualquer sequência de imagens processadas em requisições sucessivas, o
corpo da resposta a uma imagem é idêntico ao corpo que a mesma imagem
receberia numa aplicação recém-iniciada, e o resultado de `classify()` e de
`extract_text()` para uma entrada é idêntico ao resultado dessa entrada
invocada isoladamente, para qualquer prefixo de invocações anteriores. Após
qualquer invocação de `classify()` ou `extract_text()`, retornada ou com
exceção, nenhum atributo da instância do serviço contém os bytes recebidos, o
caminho recebido ou o resultado produzido. Nenhum corpo de resposta contém o
nome do Arquivo Temporário, o nome de arquivo enviado pelo cliente, nem
qualquer identificador ou token que permita recuperar imagem de requisição
anterior.

Validates: Requirements 3.16, 5.4, 10.1, 10.2, 10.5

Como o teste é organizado
--------------------------
Duas partes independentes, refletindo os dois níveis em que "estado" poderia
vazar:

1. Nível de serviço (`SafetyService`, `OcrService`): `load_model()` é
   concluído sobre dubles de `hf_hub_download`/`onnxruntime` e de
   `pytesseract` — mesmo padrão de `tests/unit/test_safety_service.py` e
   `tests/unit/test_ocr_service.py` — e uma sequência arbitrária de chamadas
   de `classify()`/`extract_text()`, algumas com entrada válida e outras
   inválida (portanto terminando em exceção), é executada. Depois de cada
   chamada, `__dict__` da instância é comparado byte a byte com o snapshot
   capturado imediatamente após `load_model()`: qualquer divergência indica
   que a chamada reteve bytes, caminho ou resultado como estado da instância.

2. Nível de router (`/extrairTextoImagem`, `/descreverImagem`): uma aplicação
   FastAPI nova e um `TestClient` novo são construídos a cada exemplo
   Hypothesis. Os três serviços de moderação são `MagicMock`s cujo
   comportamento (`extract_text`, `describe`) é derivado deterministicamente
   do **conteúdo real do Arquivo Temporário** gravado por aquela requisição
   (hash SHA-256 do arquivo), e não de um contador de chamadas — isso é o que
   torna a asserção "resposta depende só da requisição atual" observável em
   vez de trivialmente verdadeira por causa de um mock com retorno fixo. Uma
   sequência de N requisições (1 a 5), com um par de posições forçadas a
   reenviar o mesmo par de nome de arquivo e bytes, é enviada ao mesmo
   `TestClient`. A propriedade compara cada resposta da sequência com a
   resposta que uma aplicação e um cliente **novos**, configurados com o
   mesmo comportamento de mock, produziriam para a mesma entrada isolada — se
   houvesse qualquer resíduo de uma requisição anterior (por exemplo, um
   `app.state` mutado por engano, ou uma variável capturada por
   fechamento), as duas respostas divergiriam. Em seguida, os corpos são
   verificados quanto à ausência do nome de arquivo do cliente, do nome do
   Arquivo Temporário gerado (capturado via *spy* em `save_temp_file`, sem
   mockar seu comportamento real) e de qualquer padrão de UUID — a forma dos
   identificadores usados tanto para o nome do cliente quanto para o Arquivo
   Temporário.

`save_temp_file`/`remove_temp_file` não são mockados nesta segunda parte:
`UPLOADS_DIR` é redirecionada para um diretório descartável via
`unittest.mock.patch`, no mesmo padrão de `tests/property/test_prop_safety_no_side_effects.py`,
para que o Arquivo Temporário realmente exista em disco com o conteúdo da
requisição durante o processamento.
"""

import hashlib
import re
import tempfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import app.routes.analysis as analysis_module
import app.routes.vision as vision_module
from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router
from app.services.ocr_service import OcrService
from app.services.safety_service import SafetyService

# ---------------------------------------------------------------------------
# Estratégias de bytes de imagem (design, Testing Strategy)
# ---------------------------------------------------------------------------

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


def _encode_real_image(width: int, height: int, color: tuple[int, int, int], fmt: str) -> bytes:
    """Codifica uma imagem PIL real em memória — usada para exercitar o
    caminho de sucesso de classify(), e não só os de exceção."""
    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format=fmt)
    return buffer.getvalue()


decodable_image_bytes = st.builds(
    _encode_real_image,
    width=st.integers(min_value=1, max_value=16),
    height=st.integers(min_value=1, max_value=16),
    color=st.tuples(
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=0, max_value=255),
    ),
    fmt=st.sampled_from(["PNG", "JPEG", "WEBP"]),
)

any_classify_input = st.one_of(decodable_image_bytes, valid_image_bytes, invalid_image_bytes)


# ===========================================================================
# Parte 1 — Nível de serviço: __dict__ inalterado após classify()/extract_text()
# ===========================================================================


class _FakeOnnxSession:
    """Sessão ONNX de mentira: probabilidades fixas, sem tocar disco nem rede."""

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, output_names, feed):
        # Ordem dos labels do artefato: ("NSFL", "NSFW", "SFW").
        return [np.array([[0.05, 0.15, 0.80]], dtype=np.float32)]


@contextmanager
def loaded_safety_service():
    """
    `SafetyService` com `is_available` verdadeiro, apoiado numa sessão falsa —
    mesmo padrão de patch de `hf_hub_download`/`ort` usado em
    `tests/unit/test_safety_service.py`.
    """
    with patch(
        "app.services.safety_service.hf_hub_download", return_value="modelo.onnx"
    ), patch(
        "app.services.safety_service.ort.InferenceSession",
        return_value=_FakeOnnxSession(),
    ), patch("app.services.safety_service.ort.SessionOptions", MagicMock()), patch(
        "app.services.safety_service.get_safety_model_variant", return_value="s"
    ):
        service = SafetyService()
        service.load_model()
        assert service.is_available
        yield service


@contextmanager
def loaded_ocr_service(engine_text: str = "texto reconhecido"):
    """
    `OcrService` com `is_available` verdadeiro e o motor substituído — mesmo
    padrão de patch de `pytesseract` usado em `tests/unit/test_ocr_service.py`.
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


@given(calls=st.lists(any_classify_input, min_size=1, max_size=8))
@settings(max_examples=100, deadline=None)
def test_safety_service_dict_unchanged_across_classify_calls(calls: list[bytes]):
    """
    Property 16: nenhum atributo de `SafetyService` contém os bytes recebidos
    ou o resultado da classificação após `classify()` retornar ou lançar
    exceção, para qualquer prefixo de chamadas anteriores.

    Validates: Requirements 3.16
    """
    with loaded_safety_service() as service:
        snapshot = dict(service.__dict__)

        for image_bytes in calls:
            try:
                result = service.classify(image_bytes)
            except Exception:
                result = None

            assert service.__dict__ == snapshot, (
                "SafetyService.__dict__ mudou após classify() "
                f"(bytes={image_bytes!r}, antes={snapshot!r}, "
                f"depois={service.__dict__!r})"
            )

            for value in service.__dict__.values():
                assert value is not image_bytes, (
                    "SafetyService reteve referência aos bytes recebidos em "
                    f"__dict__: {service.__dict__!r}"
                )
                if result is not None:
                    assert value != result, (
                        "SafetyService reteve o resultado da classificação em "
                        f"__dict__: {service.__dict__!r}"
                    )


CALL_KINDS = ("valido", "vazio", "inexistente", "string_vazia")


@given(kinds=st.lists(st.sampled_from(CALL_KINDS), min_size=1, max_size=8))
@settings(max_examples=100, deadline=None)
def test_ocr_service_dict_unchanged_across_extract_text_calls(kinds: list[str]):
    """
    Property 16: nenhum atributo de `OcrService` contém o caminho recebido ou
    o texto reconhecido após `extract_text()` retornar ou lançar exceção, para
    qualquer prefixo de chamadas anteriores.

    Validates: Requirements 5.4
    """
    with tempfile.TemporaryDirectory(prefix="p16-ocr-") as base:
        base_path = Path(base)

        with loaded_ocr_service("texto de exemplo") as service:
            snapshot = dict(service.__dict__)

            for index, kind in enumerate(kinds):
                if kind == "valido":
                    path = base_path / f"imagem_{index}.png"
                    Image.new("RGB", (4, 4), "white").save(path)
                    arg = str(path)
                elif kind == "vazio":
                    path = base_path / f"vazio_{index}.png"
                    path.write_bytes(b"")
                    arg = str(path)
                elif kind == "inexistente":
                    arg = str(base_path / f"nao_existe_{index}.png")
                else:  # string_vazia
                    arg = ""

                try:
                    texto = service.extract_text(arg)
                except Exception:
                    texto = None

                assert service.__dict__ == snapshot, (
                    "OcrService.__dict__ mudou após extract_text() "
                    f"(caminho={arg!r}, antes={snapshot!r}, "
                    f"depois={service.__dict__!r})"
                )

                for value in service.__dict__.values():
                    assert value != arg, (
                        "OcrService reteve o caminho recebido em __dict__: "
                        f"{service.__dict__!r}"
                    )
                    if texto is not None and texto != "":
                        assert value != texto, (
                            "OcrService reteve o texto reconhecido em "
                            f"__dict__: {service.__dict__!r}"
                        )


# ===========================================================================
# Parte 2 — Nível de router: independência de sequência e ausência de vazamento
# ===========================================================================

ANALYSIS_ROUTE = "/extrairTextoImagem"
DESCRIPTION_ROUTE = "/descreverImagem"
ROUTES = (ANALYSIS_ROUTE, DESCRIPTION_ROUTE)

#: Padrão de UUID (a forma usada tanto pelo nome de Arquivo Temporário quanto
#: por qualquer token no estilo "identificador" que pudesse vazar no corpo).
_UUID_PATTERN = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

client_filenames = st.uuids().map(lambda u: f"cliente-{u.hex}.jpg")
request_items = st.tuples(client_filenames, valid_image_bytes)


@st.composite
def request_sequence(draw):
    """
    Sequência de N (2 a 5) pares (nome de arquivo do cliente, bytes), com duas
    posições forçadas a reenviar exatamente o mesmo par — é isso que permite
    comparar a resposta de uma entrada repetida em pontos diferentes da
    sequência.
    """
    n = draw(st.integers(min_value=2, max_value=5))
    items = [draw(request_items) for _ in range(n)]

    i = draw(st.integers(min_value=0, max_value=n - 1))
    j = draw(st.integers(min_value=0, max_value=n - 1).filter(lambda x: x != i))
    items[j] = items[i]

    return items, i, j


def _derive_text(data: bytes) -> str:
    """Texto de OCR derivado deterministicamente do conteúdo real do arquivo."""
    return f"OCR-{hashlib.sha256(data).hexdigest()[:24]}"


def _derive_description(data: bytes) -> str:
    """Descrição derivada deterministicamente do conteúdo real do arquivo."""
    return f"Descricao {hashlib.sha256(data).hexdigest()[:24]}"


def _build_moderation_app() -> FastAPI:
    """
    Aplicação nova com os três serviços de moderação mockados. O
    comportamento de `extract_text`/`describe` depende do conteúdo real do
    arquivo no caminho recebido (lido do disco), não de um contador de
    chamadas — assim uma resposta idêntica para entradas idênticas é uma
    propriedade observável do pipeline, e não do mock.
    """
    safety_service = MagicMock()
    safety_service.is_available = True
    safety_service.classify.side_effect = lambda _content: ("sfw", 0.1)

    ocr_service = MagicMock()
    ocr_service.is_available = True
    ocr_service.extract_text.side_effect = lambda path: _derive_text(Path(path).read_bytes())

    vision_service = MagicMock()
    vision_service.is_available = True
    vision_service.describe.side_effect = lambda path: _derive_description(
        Path(path).read_bytes()
    )

    app = FastAPI()
    app.include_router(analysis_router)
    app.include_router(vision_router)
    app.state.safety_service = safety_service
    app.state.ocr_service = ocr_service
    app.state.vision_service = vision_service
    return app


def _post_image(client: TestClient, route: str, filename: str, content: bytes):
    return client.post(route, files={"image": (filename, content, "image/jpeg")})


@given(route=st.sampled_from(ROUTES), sequence=request_sequence())
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
def test_router_response_independent_of_prior_requests_and_leaks_nothing(
    route: str, sequence
):
    """
    Property 16: cada resposta de uma sequência de N requisições sucessivas à
    mesma rota depende exclusivamente da requisição atual — é
    byte-idêntica à resposta que uma aplicação e um cliente novos
    produziriam para a mesma entrada isolada — e nenhum corpo de resposta
    contém o `filename` do cliente, o nome do Arquivo Temporário gerado, nem
    qualquer identificador no formato UUID.

    Validates: Requirements 10.1, 10.2, 10.5
    """
    items, dup_i, dup_j = sequence
    router_module = analysis_module if route == ANALYSIS_ROUTE else vision_module

    with tempfile.TemporaryDirectory(prefix="p16-uploads-") as uploads_dir_str:
        uploads_dir = Path(uploads_dir_str)

        captured_temp_names: list[str] = []
        original_save = router_module.save_temp_file

        def _spy_save(*args, **kwargs):
            temp_path = original_save(*args, **kwargs)
            captured_temp_names.append(Path(temp_path).name)
            return temp_path

        with patch("app.utils.upload_handler.UPLOADS_DIR", uploads_dir), patch.object(
            router_module, "save_temp_file", _spy_save
        ):
            app = _build_moderation_app()
            with TestClient(app) as client:
                responses = [
                    _post_image(client, route, filename, content)
                    for filename, content in items
                ]

            # --- (a) independência de sequência: cada resposta é idêntica à
            # que uma aplicação nova produziria para a mesma entrada isolada.
            for index, (filename, content) in enumerate(items):
                fresh_app = _build_moderation_app()
                with TestClient(fresh_app) as fresh_client:
                    fresh_response = _post_image(fresh_client, route, filename, content)

                assert responses[index].status_code == fresh_response.status_code, (
                    f"Status divergente na posição {index} da sequência "
                    f"(rota={route!r}): sequência={responses[index].status_code!r}, "
                    f"isolado={fresh_response.status_code!r}"
                )
                assert responses[index].json() == fresh_response.json(), (
                    f"Corpo divergente na posição {index} da sequência "
                    f"(rota={route!r}): sequência={responses[index].json()!r}, "
                    f"isolado={fresh_response.json()!r}"
                )

            # --- (a bis) a mesma entrada repetida em duas posições da
            # sequência produz corpos idênticos, independente do que veio antes.
            assert responses[dup_i].json() == responses[dup_j].json(), (
                f"Entrada idêntica nas posições {dup_i} e {dup_j} produziu "
                f"corpos diferentes (rota={route!r}): "
                f"{responses[dup_i].json()!r} != {responses[dup_j].json()!r}"
            )

        # --- (b) ausência de identificador ou token recuperável no corpo ----
        for index, (response, (filename, _content)) in enumerate(zip(responses, items)):
            body_text = response.text
            base_name = filename.rsplit(".", 1)[0]

            assert filename not in body_text, (
                f"O nome de arquivo do cliente ({filename!r}) apareceu no "
                f"corpo da resposta na posição {index} (rota={route!r}): "
                f"{body_text!r}"
            )
            assert base_name not in body_text, (
                f"O identificador do nome de arquivo do cliente ({base_name!r}) "
                f"apareceu no corpo da resposta na posição {index} "
                f"(rota={route!r}): {body_text!r}"
            )
            assert not _UUID_PATTERN.search(body_text), (
                f"Um padrão de UUID apareceu no corpo da resposta na posição "
                f"{index} (rota={route!r}): {body_text!r}"
            )

        for temp_name in captured_temp_names:
            for index, response in enumerate(responses):
                assert temp_name not in response.text, (
                    f"O nome do Arquivo Temporário ({temp_name!r}) apareceu no "
                    f"corpo da resposta na posição {index} (rota={route!r}): "
                    f"{response.text!r}"
                )
