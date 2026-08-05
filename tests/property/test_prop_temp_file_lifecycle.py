# Feature: image-moderation, Property 13: Ciclo de vida do Arquivo Temporário

"""
Property 13: Ciclo de vida do Arquivo Temporário

Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem} e qualquer
ponto de falha após a gravação do Arquivo Temporário — nenhum, OCR,
extract_documents, descrição, descrição em branco —, remove_temp_file() é
invocado como última etapa do Pipeline antes do envio da resposta, e ao final
da requisição zero Arquivos Temporários criados por ela permanecem em disco.
Se, após a invocação de remove_temp_file(), o Arquivo Temporário ainda
existir, a resposta enviada ao cliente tem status 500 com corpo
{"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
em lugar do corpo que havia sido calculado, e um registro de log de nível
ERROR é emitido.

Validates: Requirements 1.8, 2.8, 7.10, 10.3, 10.6

Abordagem para simular "remoção falha" (arquivo sobrevive a remove_temp_file):
`save_temp_file`/`remove_temp_file` NÃO são mockados — `UPLOADS_DIR` é
redirecionado para `tmp_path` via patch, e as duas funções reais gravam e
tentam remover o arquivo normalmente. Para simular a falha de remoção sem
mockar `remove_temp_file` em si, patcha-se `pathlib.Path.unlink` para um
no-op *apenas* no sub-caso "removal_fails": `remove_temp_file` continua
executando seu código real (verifica `exists()`, chama `unlink()`, não
levanta exceção porque o no-op não levanta nada), mas o arquivo permanece em
disco — exatamente como uma falha silenciosa de remoção no sistema de
arquivos real (ex.: arquivo travado por outro processo). O patch é desfeito
antes de qualquer limpeza manual do arquivo remanescente, para não poluir o
`tmp_path` compartilhado entre exemplos do Hypothesis.
"""

import contextlib
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

# Stub qwen_vl_utils antes de qualquer import de app.* (dependência pesada
# opcional, não instalada em CI; só o efeito de import importa aqui).
if "qwen_vl_utils" not in sys.modules:
    _stub = types.ModuleType("qwen_vl_utils")
    _stub.process_vision_info = lambda x: ([], [])
    sys.modules["qwen_vl_utils"] = _stub

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.routes.analysis as analysis_module
import app.routes.vision as vision_module
from app.utils.error_handlers import MSG_IMAGE_ERROR

# Assinatura JPEG válida, aceita por validate_magic_bytes.
VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 20

# Combinações (rota, ponto de falha após a gravação do Arquivo Temporário)
# exercitadas pela propriedade.
_COMBINATIONS = [
    ("/extrairTextoImagem", "none"),
    ("/extrairTextoImagem", "ocr"),
    ("/extrairTextoImagem", "extract_documents"),
    ("/descreverImagem", "none"),
    ("/descreverImagem", "describe"),
    ("/descreverImagem", "blank_describe"),
]


def _build_app(failure_point: str) -> FastAPI:
    """Monta uma app FastAPI com os serviços mockados conforme o ponto de falha."""
    test_app = FastAPI()
    test_app.include_router(analysis_module.router)
    test_app.include_router(vision_module.router)

    safety_service = MagicMock()
    safety_service.is_available = True
    safety_service.classify.return_value = ("sfw", 0.1)
    test_app.state.safety_service = safety_service

    ocr_service = MagicMock()
    ocr_service.is_available = True
    if failure_point == "ocr":
        ocr_service.extract_text.side_effect = Exception("falha no OCR")
    else:
        ocr_service.extract_text.return_value = "texto extraido"
    test_app.state.ocr_service = ocr_service

    vision_service = MagicMock()
    vision_service.is_available = True
    if failure_point == "describe":
        vision_service.describe.side_effect = Exception("falha na descricao")
    elif failure_point == "blank_describe":
        vision_service.describe.return_value = "   "
    else:
        vision_service.describe.return_value = "uma descricao valida"
    test_app.state.vision_service = vision_service

    return test_app


@given(
    combo=st.sampled_from(_COMBINATIONS),
    removal_fails=st.booleans(),
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_temp_file_lifecycle(combo, removal_fails, tmp_path, caplog):
    """
    Property 13: Ciclo de vida do Arquivo Temporário

    Para cada combinação de rota + ponto de falha pós-gravação, e para
    remoção bem-sucedida ou simulada como falha:
      - remoção bem-sucedida: zero Arquivos Temporários residuais em disco
        após a requisição, independentemente do resultado do processamento;
      - remoção falha (arquivo sobrevive): resposta 500 com o corpo de erro
        fixo, sobrescrevendo o corpo que o try-block teria calculado (mesmo
        um 200 de sucesso), e um registro de log ERROR emitido.

    Validates: Requirements 1.8, 2.8, 7.10, 10.3, 10.6
    """
    route, failure_point = combo

    test_app = _build_app(failure_point)

    caplog.clear()
    files_before = set(tmp_path.iterdir())

    with contextlib.ExitStack() as stack:
        # UPLOADS_DIR redirecionado para o sistema de arquivos real de
        # tmp_path — save_temp_file/remove_temp_file permanecem intocados.
        stack.enter_context(patch("app.utils.upload_handler.UPLOADS_DIR", tmp_path))

        # extract_documents é colaborador do router de análise, patchado no
        # namespace do módulo (não é save_temp_file/remove_temp_file).
        if failure_point == "extract_documents":
            stack.enter_context(
                patch.object(
                    analysis_module,
                    "extract_documents",
                    side_effect=Exception("falha na extracao"),
                )
            )
        else:
            stack.enter_context(
                patch.object(
                    analysis_module,
                    "extract_documents",
                    return_value={"cpf": [], "cnpj": [], "rg": []},
                )
            )

        if removal_fails:
            # Path.unlink() vira no-op: remove_temp_file() roda de verdade
            # (checa exists(), chama unlink(), não levanta), mas o arquivo
            # permanece em disco — simula a falha de remoção real.
            stack.enter_context(
                patch.object(Path, "unlink", lambda self, *a, **kw: None)
            )

        stack.enter_context(caplog.at_level(logging.ERROR))

        with TestClient(test_app) as client:
            response = client.post(
                route,
                files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
            )

    files_after = set(tmp_path.iterdir())
    new_files = files_after - files_before

    if removal_fails:
        # --- Arquivo sobrevive à remoção: 500 sobrescrevendo o corpo calculado ---
        assert response.status_code == 500, (
            f"esperado 500 quando o Arquivo Temporário sobrevive à remoção, "
            f"obtido {response.status_code} (rota={route!r}, falha={failure_point!r})"
        )
        assert response.json() == {
            "success": False,
            "sensivel": False,
            "error": MSG_IMAGE_ERROR,
        }, (
            f"corpo de erro fixo esperado, obtido {response.json()!r} "
            f"(rota={route!r}, falha={failure_point!r})"
        )
        assert any(record.levelno >= logging.ERROR for record in caplog.records), (
            f"esperado registro de log ERROR quando o Arquivo Temporário "
            f"sobrevive à remoção (rota={route!r}, falha={failure_point!r})"
        )

        # Limpeza manual (fora do patch de Path.unlink, já desfeito) para não
        # poluir o tmp_path compartilhado entre exemplos do Hypothesis.
        for f in new_files:
            f.unlink()
    else:
        # --- Remoção bem-sucedida: zero Arquivos Temporários residuais ---
        assert not new_files, (
            f"Arquivo(s) Temporário(s) residual(is) após a requisição: "
            f"{[str(f) for f in new_files]} (rota={route!r}, falha={failure_point!r})"
        )
