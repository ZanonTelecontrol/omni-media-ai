# Feature: image-moderation, Property 8: Fidelidade do corpo seguro de `/extrairTextoImagem`

"""
Property 8: Fidelidade do corpo seguro de `/extrairTextoImagem`

Para qualquer string retornada por `OcrService.extract_text()` — incluindo
vazia, com espaços nas extremidades, com acentuação, com caracteres de
controle e de comprimento arbitrário — e qualquer dicionário retornado por
`extract_documents()`, a resposta de `POST /extrairTextoImagem` após um Gate SFW
tem status 200 e corpo cujo conjunto de chaves é exatamente
`{success, sensivel, tipo, texto, cpf, cnpj, rg}`, com `texto` igual à string
retornada sem truncamento nem transformação, com `cpf`, `cnpj` e `rg` iguais
às listas homônimas do dicionário preservando a ordem dos elementos — lista
vazia quando o dicionário trouxe lista vazia — e com `tipo` pertencente a
`{"documento", "imagem"}`.

Validates: Requirements 1.4, 6.6, 6.7, 6.8
"""

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.routes.analysis import router as analysis_router

# --- estratégias do design (Testing Strategy), reaproveitadas de
# tests/property/test_prop_image_type.py -------------------------------------

ptbr_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd", "Zs", "Po"),
        whitelist_characters="áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ\n\t",
    ),
    max_size=200,
)
whitespace_text = st.text(alphabet=" \t\n\r", max_size=20)  # inclui ""
ocr_text = st.one_of(ptbr_text, whitespace_text, st.just(""))

doc_lists = st.fixed_dictionaries(
    {
        "cpf": st.lists(st.from_regex(r"\A\d{11}\Z"), max_size=3),
        "cnpj": st.lists(st.from_regex(r"\A\d{14}\Z"), max_size=3),
        "rg": st.lists(st.from_regex(r"\A\d{7,9}[0-9X]?\Z"), max_size=3),
    }
)

# Bytes JPEG mínimos válidos (magic bytes JPEG + payload arbitrário curto).
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

EXPECTED_KEYS = {"success", "sensivel", "tipo", "texto", "cpf", "cnpj", "rg"}
VALID_TYPES = {"documento", "imagem"}


def _make_app(ocr_text_value: str) -> FastAPI:
    """Monta uma app FastAPI isolada com apenas a rota de análise."""
    app = FastAPI()
    app.include_router(analysis_router)

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service_mock

    ocr_service_mock = MagicMock()
    ocr_service_mock.extract_text.return_value = ocr_text_value
    app.state.ocr_service = ocr_service_mock

    return app


@given(text=ocr_text, documents=doc_lists)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_safe_response_body_fidelity(text: str, documents: dict[str, list[str]]):
    """
    Property 8: Fidelidade do corpo seguro de `/extrairTextoImagem`

    Validates: Requirements 1.4, 6.6, 6.7, 6.8
    """
    app = _make_app(text)

    with patch("app.routes.analysis.extract_documents", return_value=documents):
        with TestClient(app) as client:
            response = client.post(
                "/extrairTextoImagem",
                files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
            )

    assert response.status_code == 200
    body = response.json()

    # Conjunto de chaves exatamente {success, sensivel, tipo, texto, cpf, cnpj, rg}
    # (igualdade de conjunto: chave extra também é violação).
    assert set(body.keys()) == EXPECTED_KEYS, (
        f"Conjunto de chaves inesperado: {set(body.keys())!r}, "
        f"esperado {EXPECTED_KEYS!r}"
    )

    assert body["success"] is True
    assert body["sensivel"] is False

    # `texto` idêntico à string retornada por extract_text(), sem truncamento
    # nem transformação.
    assert body["texto"] == text, (
        f"texto divergente: esperado {text!r}, obtido {body['texto']!r}"
    )

    # `cpf`, `cnpj` e `rg` iguais às listas homônimas do dicionário,
    # preservando a ordem dos elementos.
    assert body["cpf"] == documents["cpf"]
    assert body["cnpj"] == documents["cnpj"]
    assert body["rg"] == documents["rg"]

    # `tipo` pertence a {"documento", "imagem"}.
    assert body["tipo"] in VALID_TYPES, (
        f"tipo inesperado: {body['tipo']!r}, esperado um de {VALID_TYPES!r}"
    )
