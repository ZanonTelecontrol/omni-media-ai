# Feature: image-moderation, Property 9: Formato da resposta segura de `/descreverImagem`

"""
Property 9: Formato da resposta segura de `/descreverImagem`

Para qualquer string retornada por `VisionService.describe()`, se ela contém
pelo menos um caractere após a remoção de espaços nas extremidades, a resposta
tem status 200 e corpo cujo conjunto de chaves é exatamente
`{success, sensivel, descricao}`, com `descricao` igual à string retornada; e
se ela é vazia ou composta exclusivamente por espaços, tabulações e quebras de
linha, a resposta tem status 500 com corpo
`{"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}`,
sem a chave `descricao`.

Validates: Requirements 2.4, 2.12
"""

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.routes.vision import router as vision_router
from app.utils.error_handlers import MSG_IMAGE_ERROR

# --- estratégias ------------------------------------------------------------

# Descrições não-brancas: pelo menos um caractere não-whitespace, podendo ter
# espaços nas extremidades.
non_blank_description = st.text(min_size=1, max_size=200).filter(
    lambda s: s.strip() != ""
)

# Strings de whitespace exclusivamente (espaços, tabs, quebras de linha),
# incluindo a string vazia.
whitespace_description = st.text(alphabet=" \t\n\r", max_size=20)

# Bytes JPEG mínimos válidos (magic bytes JPEG + payload arbitrário curto).
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

EXPECTED_SUCCESS_KEYS = {"success", "sensivel", "descricao"}
EXPECTED_ERROR_BODY = {
    "success": False,
    "sensivel": False,
    "error": MSG_IMAGE_ERROR,
}


def _make_app(description_value: str) -> FastAPI:
    """Monta uma app FastAPI isolada com apenas a rota de visão."""
    app = FastAPI()
    app.include_router(vision_router)

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service_mock

    vision_service_mock = MagicMock()
    vision_service_mock.describe.return_value = description_value
    app.state.vision_service = vision_service_mock

    return app


def _post_image(app: FastAPI):
    with patch("app.routes.vision.save_temp_file") as mock_save, patch(
        "app.routes.vision.remove_temp_file"
    ):
        mock_save.return_value = MagicMock()

        with TestClient(app) as client:
            return client.post(
                "/descreverImagem",
                files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
            )


@given(description=non_blank_description)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_non_blank_description_returns_200_with_exact_keys(description: str):
    """
    Property 9 (ramo não-branco): quando `describe()` retorna uma string com
    ao menos um caractere após `strip()`, a resposta é 200 com chaves
    exatamente `{success, sensivel, descricao}` e `descricao` idêntica ao
    valor retornado (sem `strip()`).

    Validates: Requirements 2.4, 2.12
    """
    app = _make_app(description)
    response = _post_image(app)

    assert response.status_code == 200
    body = response.json()

    assert set(body.keys()) == EXPECTED_SUCCESS_KEYS, (
        f"Conjunto de chaves inesperado: {set(body.keys())!r}, "
        f"esperado {EXPECTED_SUCCESS_KEYS!r}"
    )
    assert body["success"] is True
    assert body["sensivel"] is False
    assert body["descricao"] == description, (
        f"descricao divergente: esperado {description!r}, "
        f"obtido {body['descricao']!r}"
    )


@given(description=whitespace_description)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_whitespace_only_description_returns_500_without_descricao_key(
    description: str,
):
    """
    Property 9 (ramo branco): quando `describe()` retorna uma string vazia ou
    composta exclusivamente por espaços, tabs ou quebras de linha, a resposta
    é 500 com corpo `{"success": false, "sensivel": false, "error": "Erro ao
    analisar a imagem."}`, sem a chave `descricao`.

    Validates: Requirements 2.4, 2.12
    """
    app = _make_app(description)
    response = _post_image(app)

    assert response.status_code == 500
    body = response.json()

    assert body == EXPECTED_ERROR_BODY, (
        f"Corpo inesperado: {body!r}, esperado {EXPECTED_ERROR_BODY!r}"
    )
    assert "descricao" not in body
