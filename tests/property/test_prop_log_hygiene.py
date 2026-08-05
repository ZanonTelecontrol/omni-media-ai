# Feature: image-moderation, Property 6: Nenhum log contém texto de OCR, valores de documento ou nome de arquivo do cliente

"""
Property 6: Nenhum log contém texto de OCR, valores de documento ou nome de
arquivo do cliente

Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem}, qualquer
nome de arquivo enviado pelo cliente, qualquer texto retornado por
`OcrService.extract_text()`, qualquer conjunto de valores de CPF, CNPJ e RG
retornado por `extract_documents()` e qualquer ponto de falha do Pipeline
(validação, falha do Gate, Gate concluído com Conteúdo Sensível, sucesso
pós-Gate e exceção pós-Gate), nenhum registro de log emitido durante a
requisição contém, como subsequência, o marcador embutido no texto do OCR,
nos valores de documento — na forma "crua" e na forma "pontuada" — ou no
nome de arquivo. Quando o Gate conclui (SFW ou sensível), os registros
contêm a categoria, o Score, o Threshold e o tamanho da imagem em bytes;
quando a extração de documentos conclui em `/extrairTextoImagem`, os registros
contêm a quantidade de documentos por tipo em vez dos valores.

Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5, 9.6

Sobre a construção do marcador
-------------------------------
`log_marker` é a estratégia do design (`st.uuids().map(lambda u:
f"MARCADOR-{u.hex}")`): um token improvável de colidir com qualquer conteúdo
gerado incidentalmente por outro lugar do pipeline. Ele é embutido em três
pontos por exemplo: (a) no nome de arquivo enviado (`f"{marker}.jpg"`), (b)
na string devolvida pelo `OcrService.extract_text()` mockado e (c) nos
valores de CPF/CNPJ devolvidos por um `extract_documents()` mockado — em uma
variante "pontuada" (`_punctuate`) para além da forma crua, já que aqui
controlamos o valor bruto passado pela função (o `document_extractor.py` real
normaliza para dígitos, mas este teste patcheia `extract_documents`
diretamente, então a forma pontuada precisa ser testada explicitamente).

Sobre os pontos de falha cobertos
-----------------------------------
`validation_failure` (extensão inválida, curto-circuita antes do Gate),
`gate_failure` (`is_available=False`, sem chamar `classify`), `gate_sensitive`
(Gate conclui com categoria sensível), `post_gate_success` (Pipeline completo)
e `post_gate_exception` (uma exceção genérica — sem o marcador — interrompe o
Pipeline depois que OCR e extração de documentos já concluíram e já
registraram seus logs seguros, para `/extrairTextoImagem`; depois que
`describe()` levanta, para `/descreverImagem`). Em nenhum desses pontos o
marcador aparece nos logs.

Sobre `/descreverImagem`
--------------------------
Não há OCR nem extração de documentos nessa rota. `app/routes/vision.py` não
registra em log a saída de `describe()` em lugar nenhum (confirmado por
leitura do arquivo), então o marcador embutido na descrição retornada por
`describe()` (`post_gate_success`) serve para verificar essa ausência
diretamente, além do marcador no nome de arquivo, comum a todos os pontos de
falha.
"""

from contextlib import ExitStack
from unittest.mock import MagicMock, patch
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.routes.analysis as analysis_module
import app.routes.vision as vision_module
from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router

# --- marcador único para a higiene do log (design.md, Testing Strategy, P6) ---
log_marker = st.uuids().map(lambda u: f"MARCADOR-{u.hex}")

ANALYSIS_ROUTE = "/extrairTextoImagem"
DESCRIPTION_ROUTE = "/descreverImagem"
ROUTES = (ANALYSIS_ROUTE, DESCRIPTION_ROUTE)

KINDS = (
    "validation_failure",
    "gate_failure",
    "gate_sensitive",
    "post_gate_success",
    "post_gate_exception",
)

# Cenários em que o Gate chega a concluir (SFW ou sensível) e, portanto, deve
# produzir o log positivo de categoria/score/threshold/bytes.
GATE_CONCLUDED_KINDS = frozenset({"gate_sensitive", "post_gate_success", "post_gate_exception"})

VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

_score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


def _punctuate(marker: str) -> str:
    """Variante 'pontuada' do marcador, no estilo de CPF/CNPJ formatado."""
    return f"{marker[:4]}.{marker[4:8]}.{marker[8:12]}-{marker[12:]}"


@st.composite
def scenario(draw):
    route = draw(st.sampled_from(ROUTES))
    kind = draw(st.sampled_from(KINDS))
    marker = draw(log_marker)
    extra: dict = {}
    if kind == "gate_sensitive":
        extra["category"] = draw(st.sampled_from(["nsfw", "nsfl"]))
        extra["score"] = draw(_score)
    return route, kind, marker, extra


def _filename(kind: str, marker: str) -> str:
    # Extensão inválida força o curto-circuito de validação; nos demais
    # pontos de falha, a extensão precisa ser válida para o Pipeline avançar.
    return f"{marker}.txt" if kind == "validation_failure" else f"{marker}.jpg"


@given(scenario_data=scenario())
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_log_hygiene(scenario_data, caplog, tmp_path):
    """
    Property 6: Nenhum log contém texto de OCR, valores de documento ou nome
    de arquivo do cliente

    Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5, 9.6
    """
    route, kind, marker, extra = scenario_data

    caplog.clear()
    caplog.set_level(logging.DEBUG)

    filename = _filename(kind, marker)
    ocr_text = f"texto reconhecido {marker} fim"
    punctuated = _punctuate(marker)
    documents = {"cpf": [marker], "cnpj": [punctuated], "rg": []}
    description = f"uma descricao com {marker} embutido"

    app = FastAPI()
    app.include_router(analysis_router)
    app.include_router(vision_router)

    safety_service = MagicMock()
    if kind == "gate_failure":
        safety_service.is_available = False
    else:
        safety_service.is_available = True
        if kind == "gate_sensitive":
            safety_service.classify.return_value = (extra["category"], extra["score"])
        else:
            safety_service.classify.return_value = ("sfw", 0.1)
    app.state.safety_service = safety_service

    patches = [patch("app.utils.upload_handler.UPLOADS_DIR", tmp_path)]

    if route == ANALYSIS_ROUTE:
        ocr_service = MagicMock()
        ocr_service.is_available = True
        ocr_service.extract_text.return_value = ocr_text
        app.state.ocr_service = ocr_service

        patches.append(patch.object(analysis_module, "extract_documents", return_value=documents))
        if kind == "post_gate_exception":
            # OCR e extração de documentos já concluíram (e já registraram
            # seus logs seguros) quando classify_image_type levanta — a
            # exceção em si não carrega o marcador.
            patches.append(
                patch.object(
                    analysis_module,
                    "classify_image_type",
                    side_effect=RuntimeError("falha simulada pos-gate"),
                )
            )
    else:
        vision_service = MagicMock()
        vision_service.is_available = True
        if kind == "post_gate_exception":
            vision_service.describe.side_effect = RuntimeError("falha simulada de descricao")
        else:
            vision_service.describe.return_value = description
        app.state.vision_service = vision_service

    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        with TestClient(app) as client:
            response = client.post(
                route,
                files={"image": (filename, VALID_JPEG_BYTES, "image/jpeg")},
            )

    # --- sanidade do cenário: cada kind deve produzir o status esperado ---
    if kind == "validation_failure":
        assert response.status_code == 400
    elif kind == "gate_failure":
        assert response.status_code == 503
    elif kind == "gate_sensitive":
        assert response.status_code == 200
        assert response.json()["sensivel"] is True
    elif kind == "post_gate_success":
        assert response.status_code == 200
        assert response.json()["sensivel"] is False
    elif kind == "post_gate_exception":
        assert response.status_code == 500

    records = caplog.records
    assert records, f"nenhum log capturado (kind={kind!r}, rota={route!r})"

    all_messages = [r.getMessage() for r in records]
    joined = "\n".join(all_messages)

    # --- ausência do marcador, em qualquer forma injetada ---
    assert marker not in joined, (
        f"marcador vazou no log (kind={kind!r}, rota={route!r}): {all_messages!r}"
    )
    assert punctuated not in joined, (
        f"marcador pontuado vazou no log (kind={kind!r}, rota={route!r}): {all_messages!r}"
    )
    assert filename not in joined, (
        f"nome de arquivo vazou no log (kind={kind!r}, rota={route!r}): {all_messages!r}"
    )

    # --- presença positiva: Gate concluído → categoria/score/threshold/bytes ---
    if kind in GATE_CONCLUDED_KINDS:
        assert any(
            "categoria=" in m and "score=" in m and "threshold=" in m and "bytes=" in m
            for m in all_messages
        ), f"log de conclusão do Gate ausente (kind={kind!r}, rota={route!r}): {all_messages!r}"

    # --- presença positiva: extração de documentos concluída → contagem por tipo ---
    if route == ANALYSIS_ROUTE and kind in ("post_gate_success", "post_gate_exception"):
        assert any(
            "cpf=" in m and "cnpj=" in m and "rg=" in m for m in all_messages
        ), f"log de extração de documentos ausente (kind={kind!r}): {all_messages!r}"
