# Feature: image-moderation, Property 10: Entrada inválida sempre resulta em 400 sem a chave `sensivel`

"""
Property 10: Entrada inválida sempre resulta em 400 sem a chave `sensivel`

Para qualquer requisição a `POST /extrairTextoImagem` ou `POST /descreverImagem`
cujo campo `image` viole a validação de entrada — extensão válida (em
qualquer combinação de maiúsculas/minúsculas) mas conteúdo com magic bytes
inválidos, extensão fora de `{jpg, jpeg, png, webp}` independentemente do
conteúdo, tamanho acima de 104857600 bytes, campo `image` ausente, ou campo
`image` enviado como valor de formulário que não é um arquivo — a resposta
tem status 400, corpo cujo conjunto de chaves é exatamente
`{success, error}`, com `error` igual a `"Arquivo inválido."`, e sem a chave
`sensivel`.

Validates: Requirements 1.5, 2.5

Sobre o caso de tamanho acima de 100 MB
----------------------------------------
Gerar de fato mais de 100 MB por exemplo tornaria a suíte lenta sem ganho de
sinal: a regra testada (`len(conteúdo) > 104857600` → `ValueError`) já é
coberta por `read_and_validate_size()` em `app/utils/upload_handler.py`, um
módulo protegido (R12.1) e não alterado por esta feature. Este teste substitui
`read_and_validate_size` por um `AsyncMock` cujo `side_effect` é o mesmo
`ValueError("Arquivo excede 100 MB.")` que a função real levantaria para um
arquivo grande, exercitando exatamente o mesmo caminho de tratamento de erro
no router (bloco `except ValueError` → 400) sem transferir os bytes.

Sobre o campo `image` enviado como não-arquivo
-----------------------------------------------
Quando o campo `image` chega como valor de formulário simples (não um
arquivo), o Pydantic/FastAPI rejeita a coerção para `UploadFile` e levanta
`RequestValidationError` antes de o corpo do handler ser executado — ainda
não há, nesta tarefa, um `@app.exception_handler(RequestValidationError)`
registrado em `app/main.py` (essa integração é a tarefa 19.2). Este teste
registra na app de teste o mesmo handler que a tarefa 19.2 vai instalar
(mapeando `RequestValidationError` para 400 `Arquivo inválido.` exclusivamente
nos paths `/extrairTextoImagem` e `/descreverImagem`), para validar a propriedade
exigida pelos Requirements 1.5/2.5 independentemente de quando essa fiação é
ligada em `main.py`.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router
from app.utils.error_handlers import MSG_IMAGE_INVALID
from app.utils.image_upload_handler import ACCEPTED_IMAGE_EXTENSIONS

# --- estratégias do design (Testing Strategy) --------------------------------

#: Bytes com assinatura válida de JPEG/PNG/WebP, usados quando o conteúdo em
#: si é irrelevante para a propriedade (ex.: caso de extensão inválida).
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16
VALID_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
VALID_WEBP_BYTES = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"\x00" * 16
valid_magic_bytes_content = st.sampled_from(
    [VALID_JPEG_BYTES, VALID_PNG_BYTES, VALID_WEBP_BYTES]
)


def _vary_case(ext: str, bits: int) -> str:
    """Aplica uma máscara de bits para produzir uma combinação de maiúsculas/minúsculas."""
    return "".join(
        c.upper() if (bits >> i) & 1 else c.lower() for i, c in enumerate(ext)
    )


#: Extensão pertencente a {jpg, jpeg, png, webp} em qualquer combinação de caixa.
valid_ext_any_case = st.builds(
    _vary_case,
    ext=st.sampled_from(sorted(ACCEPTED_IMAGE_EXTENSIONS)),
    bits=st.integers(min_value=0, max_value=15),
)

#: Extensão fora do conjunto aceito, comparada sem diferenciar maiúsculas de
#: minúsculas.
invalid_ext = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
    min_size=1,
    max_size=10,
).filter(lambda s: s.lower() not in ACCEPTED_IMAGE_EXTENSIONS)

#: Bytes que não correspondem a nenhuma assinatura JPEG/PNG/WebP, incluindo `b""`.
invalid_image_bytes = st.binary(min_size=0, max_size=64).filter(
    lambda b: not (
        b[:3] == b"\xFF\xD8\xFF"
        or b[:8] == b"\x89PNG\r\n\x1a\n"
        or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")
    )
)  # inclui b""

# --- montagem da app de teste --------------------------------------------------

ROUTERS = {
    "/extrairTextoImagem": analysis_router,
    "/descreverImagem": vision_router,
}
ROUTE_MODULE = {
    "/extrairTextoImagem": "app.routes.analysis",
    "/descreverImagem": "app.routes.vision",
}
ROUTES = st.sampled_from(sorted(ROUTERS))

EXPECTED_KEYS = {"success", "error"}


def _make_app(route: str) -> FastAPI:
    """
    Monta uma app FastAPI isolada com apenas o router da rota sob teste,
    serviços permissivos injetados em app.state (nunca alcançados, dado que a
    validação de arquivo falha antes do Gate de Segurança) e o handler de
    `RequestValidationError` que a tarefa 19.2 instala em `app/main.py`.
    """
    app = FastAPI()
    app.include_router(ROUTERS[route])

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service_mock

    ocr_service_mock = MagicMock()
    ocr_service_mock.extract_text.return_value = ""
    app.state.ocr_service = ocr_service_mock

    vision_service_mock = MagicMock()
    vision_service_mock.describe.return_value = "Uma descrição de teste."
    app.state.vision_service = vision_service_mock

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request, exc: RequestValidationError):
        if request.url.path in ROUTERS:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": MSG_IMAGE_INVALID},
            )
        return await request_validation_exception_handler(request, exc)

    return app


def _assert_invalid_400(response) -> None:
    assert response.status_code == 400, (
        f"Esperado status 400, obtido {response.status_code} (corpo={response.text!r})"
    )
    body = response.json()
    assert set(body.keys()) == EXPECTED_KEYS, (
        f"Conjunto de chaves inesperado: {set(body.keys())!r}, "
        f"esperado {EXPECTED_KEYS!r}"
    )
    assert body["success"] is False
    assert body["error"] == MSG_IMAGE_INVALID
    assert "sensivel" not in body


# --- propriedade: extensão válida, magic bytes inválidos ---------------------


@given(route=ROUTES, ext=valid_ext_any_case, content=invalid_image_bytes)
@settings(max_examples=100)
def test_valid_extension_but_invalid_magic_bytes_returns_400(
    route: str, ext: str, content: bytes
) -> None:
    """
    Property 10 (caso 1): extensão pertencente a {jpg, jpeg, png, webp} em
    qualquer combinação de caixa, mas conteúdo cujos magic bytes não
    correspondem a JPEG/PNG/WebP (incluindo `b""`) — 400 em ambas as rotas.

    Validates: Requirements 1.5, 2.5
    """
    app = _make_app(route)
    with TestClient(app) as client:
        response = client.post(
            route,
            files={"image": (f"imagem.{ext}", content, "application/octet-stream")},
        )
    _assert_invalid_400(response)


# --- propriedade: extensão inválida, qualquer conteúdo ------------------------


@given(
    route=ROUTES,
    ext=invalid_ext,
    content=st.one_of(invalid_image_bytes, valid_magic_bytes_content),
)
@settings(max_examples=100)
def test_invalid_extension_returns_400_regardless_of_content(
    route: str, ext: str, content: bytes
) -> None:
    """
    Property 10 (caso 2): extensão fora de {jpg, jpeg, png, webp}
    (case-insensitive) sempre resulta em 400, independentemente de o conteúdo
    ter magic bytes válidos ou inválidos.

    Validates: Requirements 1.5, 2.5
    """
    app = _make_app(route)
    with TestClient(app) as client:
        response = client.post(
            route,
            files={"image": (f"imagem.{ext}", content, "application/octet-stream")},
        )
    _assert_invalid_400(response)


# --- propriedade: tamanho acima de 104857600 bytes ----------------------------


@given(route=ROUTES, ext=valid_ext_any_case)
@settings(max_examples=100)
def test_oversized_content_returns_400(route: str, ext: str) -> None:
    """
    Property 10 (caso 3): tamanho superior a 104857600 bytes sempre resulta
    em 400. `read_and_validate_size()` é substituída por um `AsyncMock` que
    levanta o mesmo `ValueError` que a função real levantaria para um arquivo
    grande (ver docstring do módulo), mantendo o teste rápido.

    Validates: Requirements 1.5, 2.5
    """
    app = _make_app(route)
    module = ROUTE_MODULE[route]
    with patch(
        f"{module}.read_and_validate_size",
        new=AsyncMock(side_effect=ValueError("Arquivo excede 100 MB.")),
    ):
        with TestClient(app) as client:
            response = client.post(
                route,
                files={"image": (f"imagem.{ext}", VALID_JPEG_BYTES, "image/jpeg")},
            )
    _assert_invalid_400(response)


# --- propriedade: campo `image` ausente ---------------------------------------


@given(route=ROUTES)
@settings(max_examples=100)
def test_missing_image_field_returns_400(route: str) -> None:
    """
    Property 10 (caso 4): requisição sem o campo `image` sempre resulta em
    400 — `image: UploadFile | None = File(default=None)` faz o campo
    ausente cair no corpo do handler em vez do 422 automático do FastAPI.

    Validates: Requirements 1.5, 2.5
    """
    app = _make_app(route)
    with TestClient(app) as client:
        response = client.post(route)
    _assert_invalid_400(response)


# --- propriedade: campo `image` enviado como não-arquivo ----------------------


@given(route=ROUTES, value=st.text(max_size=20))
@settings(max_examples=100)
def test_non_file_image_field_returns_400(route: str, value: str) -> None:
    """
    Property 10 (caso 5): campo `image` enviado como valor de formulário
    simples (não um arquivo, incluindo string vazia) sempre resulta em 400.

    Validates: Requirements 1.5, 2.5
    """
    app = _make_app(route)
    with TestClient(app) as client:
        response = client.post(route, data={"image": value})
    _assert_invalid_400(response)
