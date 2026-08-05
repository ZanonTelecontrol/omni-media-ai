# Feature: image-moderation, Property 3: Nenhum efeito colateral antes de um SFW confirmado

"""
Property 3: Nenhum efeito colateral antes de um SFW confirmado

Para qualquer rota em `{POST /extrairTextoImagem, POST /descreverImagem}` e qualquer
requisição que não alcance um Gate de Segurança concluído com sucesso e com
categoria `"sfw"` — falha de validação de arquivo, classificação como Conteúdo
Sensível, ou qualquer modo de falha do Gate — ao final da requisição o número
de invocações de `save_temp_file()`, `OcrService.extract_text()` e
`VisionService.describe()` é zero, e o conjunto de arquivos em `UPLOADS_DIR` é
idêntico ao conjunto existente antes da requisição. Quando a falha é de
validação de arquivo, o número de invocações de `SafetyService.classify()`
também é zero. Para qualquer requisição que alcance um Gate SFW, o número de
Arquivos Temporários existentes em `UPLOADS_DIR` em qualquer instante é no
máximo 1.

Validates: Requirements 7.2, 7.3, 7.4, 7.5, 7.6, 7.7

Como o teste observa o sistema de arquivos e as invocações
------------------------------------------------------------
`save_temp_file` e `remove_temp_file` **não são mockados**: `UPLOADS_DIR` (em
`app.utils.upload_handler`) é apontada, via `unittest.mock.patch`, para um
diretório temporário descartável criado a cada exemplo, e a asserção é feita
sobre o conteúdo real desse diretório antes e depois da requisição —
comparação de snapshot, não de mock. `save_temp_file` referencia `UPLOADS_DIR`
como global do módulo em tempo de chamada (não em tempo de import), então o
patch afeta os dois routers igualmente, já que ambos apenas importam a função.

`save_temp_file` é observado por um *spy* (wrapper que delega à implementação
real e conta invocações, no mesmo padrão da fixture `call_log` de
`tests/conftest.py`) instalado apenas no namespace do router exercitado nesse
exemplo. `SafetyService.classify()`, `OcrService.extract_text()` e
`VisionService.describe()` são `MagicMock`s injetados em `app.state`, contados
diretamente via `.call_count` — mais simples que espionar métodos de instância.

Modos de falha do Gate cobertos: indisponível (`is_available=False`), exceção
arbitrária em `classify()`, contrato malformado (categoria desconhecida,
aridade errada, Score fora de [0,1] ou `NaN`) e timeout (`classify()` mais
lento que `SAFETY_TIMEOUT_MS`, reduzido para o teste ser rápido). O modo
"saturado" (semáforo de admissão sem vaga) é deliberadamente **escopado fora**
deste teste de propriedade: forçar saturação de forma determinística exige
substituir o semáforo global do gate por um outro sem permissões, o que é
exercitado de forma mais confiável e isolada em `tests/unit/test_safety_gate.py`
do que dentro de uma propriedade que já varia rota, motivo e bytes.
"""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.routes.analysis as analysis_module
import app.routes.vision as vision_module
from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router

# --- estratégias de bytes de imagem (design, Testing Strategy) --------------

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

ANALYSIS_ROUTE = "/extrairTextoImagem"
DESCRIPTION_ROUTE = "/descreverImagem"
ROUTES = (ANALYSIS_ROUTE, DESCRIPTION_ROUTE)

KINDS = (
    "invalid_ext",  # validação: extensão fora do conjunto aceito
    "bad_magic",  # validação: magic bytes não correspondem a nenhum formato
    "sensitive",  # gate concluído com categoria != "sfw"
    "gate_unavailable",  # gate: is_available == False
    "gate_exception",  # gate: classify() levanta exceção
    "gate_malformed",  # gate: classify() retorna contrato inválido
    "gate_timeout",  # gate: classify() mais lento que SAFETY_TIMEOUT_MS
    "sfw_success",  # gate concluído com categoria == "sfw"
)

#: Retornos malformados de classify() — mesmo catálogo de
#: tests/unit/test_safety_gate.py::TestMalformed.
MALFORMED_RESULTS = (
    None,
    "sfw",
    ("sfw",),
    ("sfw", 0.5, "extra"),
    ("desconhecida", 0.5),
    ("sfw", 1),
    ("sfw", float("nan")),
    ("sfw", -0.01),
    ("sfw", 1.01),
)

EXCEPTION_TYPES = (ValueError, RuntimeError, OSError, KeyError, Exception)


@st.composite
def scenario(draw):
    """
    Combina rota, motivo do não-SFW (ou sucesso) e os bytes/parâmetros
    necessários para cada motivo, garantindo que os bytes gerados sejam
    coerentes com o ponto do Pipeline em que a requisição deve falhar (ou
    prosseguir).
    """
    route = draw(st.sampled_from(ROUTES))
    kind = draw(st.sampled_from(KINDS))

    if kind == "invalid_ext":
        content = draw(st.binary(max_size=32))
        filename = "arquivo.txt"
    elif kind == "bad_magic":
        content = draw(invalid_image_bytes)
        filename = "arquivo.jpg"
    else:
        content = draw(valid_image_bytes)
        filename = "arquivo.jpg"

    extra: dict = {}
    if kind == "sensitive":
        extra["category"] = draw(st.sampled_from(["nsfw", "nsfl"]))
        extra["score"] = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
    elif kind == "gate_exception":
        extra["exc_type"] = draw(st.sampled_from(EXCEPTION_TYPES))
    elif kind == "gate_malformed":
        extra["malformed"] = draw(st.sampled_from(MALFORMED_RESULTS))

    return route, kind, filename, content, extra


def _configure_safety_service(safety_service: MagicMock, kind: str, extra: dict) -> None:
    if kind in ("invalid_ext", "bad_magic"):
        # Nunca deveria ser consultado: a validação falha antes do gate.
        safety_service.is_available = True
        safety_service.classify.return_value = ("sfw", 0.1)
    elif kind == "sensitive":
        safety_service.is_available = True
        safety_service.classify.return_value = (extra["category"], extra["score"])
    elif kind == "gate_unavailable":
        safety_service.is_available = False
    elif kind == "gate_exception":
        safety_service.is_available = True
        safety_service.classify.side_effect = extra["exc_type"]("erro simulado")
    elif kind == "gate_malformed":
        safety_service.is_available = True
        safety_service.classify.return_value = extra["malformed"]
    elif kind == "gate_timeout":
        safety_service.is_available = True

        def _slow_classify(_image_bytes):
            time.sleep(0.3)
            return "sfw", 0.1

        safety_service.classify.side_effect = _slow_classify
    elif kind == "sfw_success":
        safety_service.is_available = True
        safety_service.classify.return_value = ("sfw", 0.1)
    else:  # pragma: no cover - defensivo
        raise AssertionError(f"kind desconhecido: {kind!r}")


@given(scenario())
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
def test_no_side_effects_before_confirmed_sfw(scenario_data):
    """
    Property 3: Nenhum efeito colateral antes de um SFW confirmado

    Validates: Requirements 7.2, 7.3, 7.4, 7.5, 7.6, 7.7
    """
    route, kind, filename, content, extra = scenario_data

    import tempfile

    with tempfile.TemporaryDirectory(prefix="p3-uploads-") as uploads_dir_str:
        uploads_dir = Path(uploads_dir_str)
        files_before = set(p.name for p in uploads_dir.iterdir())

        safety_service = MagicMock()
        _configure_safety_service(safety_service, kind, extra)

        # Instantes em que extract_text/describe são invocados: quantos
        # Arquivos Temporários existem em UPLOADS_DIR nesse momento.
        ocr_call_snapshots: list[int] = []
        vision_call_snapshots: list[int] = []

        def _extract_text_side_effect(_path):
            ocr_call_snapshots.append(len(list(uploads_dir.iterdir())))
            return ""

        def _describe_side_effect(_path):
            vision_call_snapshots.append(len(list(uploads_dir.iterdir())))
            return "Descrição de teste."

        ocr_service = MagicMock()
        ocr_service.is_available = True
        ocr_service.extract_text.side_effect = _extract_text_side_effect

        vision_service = MagicMock()
        vision_service.is_available = True
        vision_service.describe.side_effect = _describe_side_effect

        app = FastAPI()
        app.include_router(analysis_router)
        app.include_router(vision_router)
        app.state.safety_service = safety_service
        app.state.ocr_service = ocr_service
        app.state.vision_service = vision_service

        router_module = analysis_module if route == ANALYSIS_ROUTE else vision_module
        original_save = router_module.save_temp_file
        save_calls: list[tuple] = []

        def _spy_save(*args, **kwargs):
            save_calls.append(args)
            return original_save(*args, **kwargs)

        gate_timeout_patch = (
            patch("app.utils.safety_gate.get_safety_timeout_ms", return_value=50)
            if kind == "gate_timeout"
            else patch("app.utils.safety_gate.get_safety_threshold", return_value=0.5)
        )

        with patch("app.utils.upload_handler.UPLOADS_DIR", uploads_dir), patch.object(
            router_module, "save_temp_file", _spy_save
        ), gate_timeout_patch:
            with TestClient(app) as client:
                response = client.post(
                    route,
                    files={"image": (filename, content, "image/jpeg")},
                )

        files_after = set(p.name for p in uploads_dir.iterdir())

        # --- Nenhum arquivo residual, em qualquer motivo de não-SFW ---------
        if kind != "sfw_success":
            assert files_after == files_before, (
                f"Arquivos residuais para kind={kind!r} rota={route!r}: "
                f"antes={files_before!r}, depois={files_after!r}"
            )
            assert len(save_calls) == 0, (
                f"save_temp_file() foi invocado para kind={kind!r} rota={route!r} "
                f"(chamadas={save_calls!r})"
            )
            assert ocr_service.extract_text.call_count == 0, (
                f"extract_text() foi invocado para kind={kind!r} rota={route!r}"
            )
            assert vision_service.describe.call_count == 0, (
                f"describe() foi invocado para kind={kind!r} rota={route!r}"
            )

        # --- Falha de validação: classify() também não é invocado -----------
        if kind in ("invalid_ext", "bad_magic"):
            assert response.status_code == 400
            assert safety_service.classify.call_count == 0, (
                f"classify() foi invocado numa falha de validação "
                f"(kind={kind!r} rota={route!r})"
            )

        # --- Conteúdo Sensível: gate concluiu, mas categoria != sfw ----------
        elif kind == "sensitive":
            assert response.status_code == 200
            assert response.json()["sensivel"] is True
            assert safety_service.classify.call_count == 1

        # --- Modos de falha do Gate: sempre 503, nunca prossegue -------------
        elif kind in ("gate_unavailable", "gate_exception", "gate_malformed", "gate_timeout"):
            assert response.status_code == 503, (
                f"Esperado 503 para kind={kind!r} rota={route!r}, "
                f"obtido {response.status_code} corpo={response.json()!r}"
            )
            if kind == "gate_unavailable":
                assert safety_service.classify.call_count == 0

        # --- Gate SFW: no máximo 1 Arquivo Temporário em qualquer instante ---
        elif kind == "sfw_success":
            assert response.status_code == 200
            assert response.json()["sensivel"] is False
            assert safety_service.classify.call_count == 1
            assert len(save_calls) == 1, (
                f"save_temp_file() deveria ser invocado exatamente uma vez "
                f"no caminho SFW (rota={route!r}), obtido {len(save_calls)!r}"
            )

            if route == ANALYSIS_ROUTE:
                assert ocr_service.extract_text.call_count == 1
                assert vision_service.describe.call_count == 0
                snapshots = ocr_call_snapshots
            else:
                assert vision_service.describe.call_count == 1
                assert ocr_service.extract_text.call_count == 0
                snapshots = vision_call_snapshots

            assert snapshots and all(count <= 1 for count in snapshots), (
                f"Mais de 1 Arquivo Temporário presente em UPLOADS_DIR durante "
                f"o processamento (rota={route!r}): snapshots={snapshots!r}"
            )

            # Após o `finally` (remove_temp_file), nenhum arquivo permanece.
            assert files_after == files_before, (
                f"Arquivo Temporário não removido no caminho SFW (rota={route!r}): "
                f"antes={files_before!r}, depois={files_after!r}"
            )
