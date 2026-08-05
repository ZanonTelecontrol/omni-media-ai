# Feature: image-moderation
#
# Property 11: Qualquer exceção pós-Gate resulta em 500, e nunca em 503
#
# Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem} e qualquer
# subclasse de Exception levantada por OcrService.extract_text(), por
# extract_documents() ou por VisionService.describe() após a imagem ter sido
# classificada como "sfw", a resposta tem status 500 com corpo cujo conjunto de
# chaves é exatamente {success, sensivel, error}, com sensivel igual a false e
# sem as chaves tipo, texto, cpf, cnpj, rg e descricao; o colaborador que
# falhou não é reinvocado na mesma requisição; e o status da resposta nunca é
# 503, que fica reservado exclusivamente para falhas do Gate de Segurança.
#
# Property 12: Falha de gravação em disco resulta em 507
#
# Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem} e
# qualquer subclasse de OSError levantada por save_temp_file(), a resposta tem
# status 507 com corpo cujo conjunto de chaves é exatamente
# {success, sensivel, error}, com success igual a false, sensivel igual a
# false e error igual a "Erro ao analisar a imagem.".
#
# Validates: Requirements 1.6, 1.7, 2.6, 2.7, 4.6, 6.11

import sys
import types
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

# Stub qwen_vl_utils before any app imports (importado transitivamente por
# app.routes.vision -> VisionService).
if "qwen_vl_utils" not in sys.modules:
    stub = types.ModuleType("qwen_vl_utils")
    stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = stub

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.error_handlers import MSG_IMAGE_ERROR

# Bytes JPEG mínimos válidos (magic bytes JPEG + payload arbitrário curto).
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

EXPECTED_KEYS = {"success", "sensivel", "error"}
FORBIDDEN_KEYS = {"tipo", "texto", "cpf", "cnpj", "rg", "descricao"}

# Path que garantidamente não existe no sistema de arquivos: usado como
# retorno falso de save_temp_file() quando ele não é o colaborador sob teste,
# evitando escrita real em disco e evitando que o guard
# `Path(temp_path).exists()` do `finally` sobrescreva a resposta com 500.
FAKE_TEMP_PATH = Path("/tmp/image-moderation-test-nonexistent-path.jpg")

# --- Estratégias de classes de exceção -------------------------------------

# P11: qualquer subclasse de Exception.
exception_classes = st.sampled_from([ValueError, RuntimeError, KeyError, TypeError, MemoryError])

# P12: qualquer subclasse de OSError.
os_error_classes = st.sampled_from([OSError, PermissionError, FileNotFoundError, IsADirectoryError])

# --- Casos (rota, colaborador, status esperado, estratégia de exceção) -----

CASES = [
    ("/extrairTextoImagem", "save_temp_file", 507, os_error_classes),
    ("/extrairTextoImagem", "extract_text", 500, exception_classes),
    ("/extrairTextoImagem", "extract_documents", 500, exception_classes),
    ("/descreverImagem", "save_temp_file", 507, os_error_classes),
    ("/descreverImagem", "describe", 500, exception_classes),
]


def _case_with_exception(case):
    """Associa cada caso à estratégia de exceção correta (OSError vs Exception)."""
    _route, _collaborator, _status, exc_strategy = case
    return st.tuples(st.just(case), exc_strategy)


case_and_exception_class = st.sampled_from(CASES).flatmap(_case_with_exception)


def _build_app(route: str):
    """Monta uma app FastAPI isolada com apenas o router da rota sob teste."""
    if route == "/extrairTextoImagem":
        from app.routes.analysis import router
    else:
        from app.routes.vision import router

    app = FastAPI()
    app.include_router(router)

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

    return app, ocr_service_mock, vision_service_mock


@given(case_and_exc=case_and_exception_class, message=st.text(max_size=50))
@settings(max_examples=100)
def test_p11_p12_post_gate_errors_500_or_507_never_503(case_and_exc, message):
    """
    P11: exceção de qualquer colaborador pós-Gate (extract_text,
    extract_documents, describe) -> 500, nunca 503.
    P12: OSError de save_temp_file -> 507.

    Em ambos os casos: corpo com chaves exatas {success, sensivel, error},
    sensivel=false, ausência de tipo/texto/cpf/cnpj/rg/descricao, e o
    colaborador que falhou não é reinvocado.
    """
    (route, collaborator, expected_status, _exc_strategy), exc_class = case_and_exc
    exc = exc_class(message)

    module_name = "app.routes.analysis" if route == "/extrairTextoImagem" else "app.routes.vision"

    app, ocr_service_mock, vision_service_mock = _build_app(route)

    if collaborator == "extract_text":
        ocr_service_mock.extract_text.side_effect = exc
    if collaborator == "describe":
        vision_service_mock.describe.side_effect = exc

    with ExitStack() as stack:
        mock_save = stack.enter_context(patch(f"{module_name}.save_temp_file"))
        stack.enter_context(patch(f"{module_name}.remove_temp_file"))

        if collaborator == "save_temp_file":
            mock_save.side_effect = exc
        else:
            mock_save.return_value = FAKE_TEMP_PATH

        mock_extract_docs = None
        if route == "/extrairTextoImagem":
            mock_extract_docs = stack.enter_context(patch("app.routes.analysis.extract_documents"))
            if collaborator == "extract_documents":
                mock_extract_docs.side_effect = exc
            else:
                mock_extract_docs.return_value = {"cpf": [], "cnpj": [], "rg": []}

        with TestClient(app) as client:
            response = client.post(
                route,
                files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
            )

        # --- Colaborador que falhou não é reinvocado na mesma requisição ---
        if collaborator == "save_temp_file":
            assert mock_save.call_count == 1
        elif collaborator == "extract_text":
            assert ocr_service_mock.extract_text.call_count == 1
        elif collaborator == "extract_documents":
            assert mock_extract_docs.call_count == 1
        elif collaborator == "describe":
            assert vision_service_mock.describe.call_count == 1

    # --- Status nunca é 503 (reservado ao Gate de Segurança) ---
    assert response.status_code != 503

    # --- Status é exatamente o esperado (507 para save_temp_file, 500 para o resto) ---
    assert response.status_code == expected_status, (
        f"status inesperado para {route}/{collaborator}: "
        f"{response.status_code!r}, esperado {expected_status!r}"
    )

    body = response.json()

    # Conjunto de chaves exatamente {success, sensivel, error}.
    assert set(body.keys()) == EXPECTED_KEYS, (
        f"Conjunto de chaves inesperado: {set(body.keys())!r}, esperado {EXPECTED_KEYS!r}"
    )
    assert not (set(body.keys()) & FORBIDDEN_KEYS)

    assert body["success"] is False
    assert body["sensivel"] is False
    assert body["error"] == MSG_IMAGE_ERROR
