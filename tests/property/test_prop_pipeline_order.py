# Feature: image-moderation, Property 4: Ordem, cardinalidade e argumentos das invocações do Pipeline

"""
Property 4: Ordem, cardinalidade e argumentos das invocações do Pipeline

Para qualquer rota em {POST /extrairTextoImagem, POST /descreverImagem}, qualquer
entrada e qualquer ponto de interrupção do Pipeline, a sequência registrada
de invocações é um prefixo da sequência canônica
`validate_image_extension → read_and_validate_size → validate_magic_bytes →
SafetyService.classify → save_temp_file → (OcrService.extract_text |
VisionService.describe) → remove_temp_file`, sem que uma etapa inicie antes
da conclusão da anterior. Além disso: `SafetyService.classify()` é invocado
no máximo uma vez por requisição, e exatamente uma vez quando as validações
de arquivo passam e o serviço está disponível, para qualquer conjunto de
campos de formulário, parâmetros de consulta e cabeçalhos HTTP adicionais
enviados; quando mais de uma validação de arquivo é violada simultaneamente,
apenas as validações até a primeira falha são executadas; `extract_documents()`
é invocado exatamente uma vez por requisição bem-sucedida de
`/extrairTextoImagem`, recebendo a string idêntica à retornada por
`extract_text()`; e o argumento passado a `describe()` e a `extract_text()` é
o caminho de um arquivo existente em disco no momento da invocação.

Validates: Requirements 1.1, 2.1, 2.9, 6.5, 7.1, 7.8, 7.9, 12.4

Sobre a nuance de "exatamente uma vez quando as validações passam"
--------------------------------------------------------------------
O enunciado do design fala em "validações de arquivo" (extensão, tamanho,
magic bytes) — não inclui `SafetyService.is_available`. R4.2 exige que
`classify()` **não** seja invocado quando `is_available` é `False`, ainda que
as três validações de arquivo tenham passado. Este teste, portanto, verifica
`classify_count == 1` sempre que as três validações de arquivo passam *e* o
serviço está disponível, e `classify_count == 0` em qualquer outro caso —
consistente com R4.2, R7.5 e com a implementação de `run_safety_gate()`.

Sobre a fixture `call_log` e a construção "from scratch"
-----------------------------------------------------------
A fixture `call_log` de `tests/conftest.py` usa `monkeypatch`, que é
function-scoped: sob `@given`, o corpo do teste é executado várias vezes por
uma única resolução de fixtures, então um spy instalado uma vez vazaria seu
estado entre exemplos. Este arquivo reimplementa o mesmo padrão de spy
localmente, mas construído inteiramente dentro do corpo do teste (via
`unittest.mock.patch` como gerenciador de contexto, desfeito ao final de cada
exemplo), sem depender de nenhuma fixture do pytest — daí não ser necessário
`suppress_health_check=[HealthCheck.function_scoped_fixture]`.

`classify()` e `extract_text()`/`describe()` não são funções livres do
namespace do router (vivem em mocks de serviço injetados em `app.state`), por
isso são observados registrando a chamada dentro do próprio `side_effect` do
mock, usando os nomes literais `"classify"` e `"process"` — os mesmos nomes
usados em `CANONICAL_ORDER` — para compor a mesma sequência que as demais
etapas espionadas.

Modos de falha do Gate cobertos e escopo deliberado
------------------------------------------------------
Cobrimos: indisponível (`is_available=False`, classify nunca invocado),
exceção arbitrária em `classify()` (classify invocado, depois falha) e
contrato malformado (classify invocado, retorno inválido). O modo "saturado"
e o modo "timeout" dependem de janelas de tempo/threads concorrentes cuja
verificação precisa já é o objeto de outras propriedades (P2, P3, P5);
incluí-los aqui introduziria condições de corrida na contagem de `classify()`
sem agregar cobertura nova sobre ordem/cardinalidade/argumentos.
"""

import string
import tempfile
from contextlib import ExitStack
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

# ---------------------------------------------------------------------------
# Constantes reaproveitadas de tests/conftest.py (mesmos valores literais).
# ---------------------------------------------------------------------------

CANONICAL_ORDER = [
    "validate_image_extension",
    "read_and_validate_size",
    "validate_magic_bytes",
    "classify",
    "save_temp_file",
    "process",
    "remove_temp_file",
]

SPIED_FUNCTIONS = (
    "validate_image_extension",
    "read_and_validate_size",
    "validate_magic_bytes",
    "save_temp_file",
    "remove_temp_file",
)

ANALYSIS_ROUTE = "/extrairTextoImagem"
DESCRIPTION_ROUTE = "/descreverImagem"
ROUTES = (ANALYSIS_ROUTE, DESCRIPTION_ROUTE)

# --- estratégias de bytes de imagem (mesmo padrão de test_prop_safety_no_side_effects.py) ---

jpeg_bytes = st.binary(min_size=10, max_size=100).map(lambda b: b"\xFF\xD8\xFF" + b)
png_bytes = st.binary(min_size=10, max_size=100).map(lambda b: b"\x89PNG\r\n\x1a\n" + b)
webp_bytes = st.binary(min_size=4, max_size=100).map(
    lambda b: b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b
)
valid_image_bytes = st.one_of(jpeg_bytes, png_bytes, webp_bytes)


def _is_valid_magic(b: bytes) -> bool:
    return (
        b[:3] == b"\xFF\xD8\xFF"
        or b[:8] == b"\x89PNG\r\n\x1a\n"
        or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")
    )


invalid_image_bytes = st.binary(min_size=0, max_size=64).filter(
    lambda b: not _is_valid_magic(b)
)  # inclui b""

oversized_bytes = st.binary(min_size=60, max_size=100)  # > MAX_FILE_SIZE_BYTES patcheado (50)
oversized_bad_magic_bytes = oversized_bytes.filter(lambda b: not _is_valid_magic(b))

EXCEPTION_TYPES = (ValueError, RuntimeError, OSError, KeyError, Exception)

MALFORMED_RESULTS = (
    None,
    "sfw",
    ("sfw",),
    ("sfw", 0.5, "extra"),
    ("desconhecida", 0.5),
    ("sfw", 1),
    ("sfw", float("nan")),
    ("sfw", -0.01),
)

_score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_ocr_text = st.text(max_size=40)

# extra campos de formulário, parâmetros de consulta e cabeçalhos: as rotas só
# declaram `image`, então qualquer outro campo deve ser ignorado (R2.9, R12.4).
_extra_key = st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=6).filter(
    lambda s: s != "image"
)
_extra_value = st.text(alphabet=string.ascii_letters + string.digits, min_size=0, max_size=6)
extra_fields = st.dictionaries(keys=_extra_key, values=_extra_value, max_size=3)

KINDS = (
    "invalid_ext",  # só a extensão é inválida
    "invalid_size",  # só o tamanho excede o limite
    "bad_magic",  # só os magic bytes são inválidos
    "multi_ext_size",  # extensão E tamanho violados simultaneamente
    "multi_ext_magic",  # extensão E magic bytes violados simultaneamente
    "multi_size_magic",  # tamanho E magic bytes violados simultaneamente
    "sensitive",  # validações passam, gate conclui com categoria sensível
    "gate_unavailable",  # validações passam, is_available é False
    "gate_exception",  # validações passam, classify() levanta exceção
    "gate_malformed",  # validações passam, classify() retorna contrato inválido
    "sfw_success",  # pipeline completo, gate SFW
)

# kinds em que as três validações de arquivo (extensão, tamanho, magic bytes)
# não passam todas — nesses casos classify() nunca deve ser invocado.
VALIDATION_FAILURE_KINDS = frozenset(
    {"invalid_ext", "invalid_size", "bad_magic", "multi_ext_size", "multi_ext_magic", "multi_size_magic"}
)

# kinds em que MAX_FILE_SIZE_BYTES precisa ser reduzido para o teste ser rápido.
SIZE_PATCHED_KINDS = frozenset({"invalid_size", "multi_ext_size", "multi_size_magic"})

PATCHED_MAX_FILE_SIZE_BYTES = 50


@st.composite
def scenario(draw):
    route = draw(st.sampled_from(ROUTES))
    kind = draw(st.sampled_from(KINDS))
    extra_form = draw(extra_fields)
    extra_query = draw(extra_fields)
    extra_headers = draw(extra_fields)

    if kind == "invalid_ext":
        filename = "arquivo.txt"
        content = draw(valid_image_bytes)
    elif kind == "invalid_size":
        filename = "arquivo.jpg"
        content = draw(oversized_bytes)
    elif kind == "bad_magic":
        filename = "arquivo.jpg"
        content = draw(invalid_image_bytes)
    elif kind == "multi_ext_size":
        filename = "arquivo.txt"
        content = draw(oversized_bytes)
    elif kind == "multi_ext_magic":
        filename = "arquivo.txt"
        content = draw(invalid_image_bytes)
    elif kind == "multi_size_magic":
        filename = "arquivo.jpg"
        content = draw(oversized_bad_magic_bytes)
    else:
        filename = "arquivo.jpg"
        content = draw(valid_image_bytes)

    extra: dict = {"ocr_text": draw(_ocr_text)}
    if kind == "sensitive":
        extra["category"] = draw(st.sampled_from(["nsfw", "nsfl"]))
        extra["score"] = draw(_score)
    elif kind == "gate_exception":
        extra["exc_type"] = draw(st.sampled_from(EXCEPTION_TYPES))
    elif kind == "gate_malformed":
        extra["malformed"] = draw(st.sampled_from(MALFORMED_RESULTS))

    return route, kind, filename, content, extra, extra_form, extra_query, extra_headers


def _spy(name: str, original, call_log: list):
    """Wrapper que registra a invocação e delega à implementação real."""

    def wrapper(*args, **kwargs):
        call_log.append((name, args))
        return original(*args, **kwargs)

    return wrapper


def _make_safety_service(kind: str, extra: dict, call_log: list) -> MagicMock:
    service = MagicMock()

    if kind == "gate_unavailable":
        service.is_available = False
        return service

    service.is_available = True

    def _classify(image_bytes):
        call_log.append(("classify", (image_bytes,)))
        if kind == "sensitive":
            return extra["category"], extra["score"]
        if kind == "gate_exception":
            raise extra["exc_type"]("erro simulado")
        if kind == "gate_malformed":
            return extra["malformed"]
        # sfw_success (e qualquer outro kind que chegue ao gate com sucesso)
        return "sfw", 0.1

    service.classify.side_effect = _classify
    return service


def _make_process_service(route: str, ocr_text: str, call_log: list) -> MagicMock:
    """
    Mock de OcrService/VisionService cujo método de processamento registra a
    invocação como `"process"` e verifica que o caminho recebido aponta para
    um arquivo existente no momento exato da chamada (R12.4).
    """
    service = MagicMock()
    service.is_available = True

    def _process(path):
        call_log.append(("process", (path,)))
        assert Path(path).exists(), (
            f"Path(arg).exists() é False no momento da invocação de "
            f"describe()/extract_text(): {path!r}"
        )
        if route == ANALYSIS_ROUTE:
            return ocr_text
        return "uma descrição de teste não-branca"

    if route == ANALYSIS_ROUTE:
        service.extract_text.side_effect = _process
    else:
        service.describe.side_effect = _process
    return service


def _apply_all(patches: list) -> ExitStack:
    """Combina uma lista de `unittest.mock._patch` num único gerenciador de contexto."""
    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack


@given(scenario())
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_pipeline_order_cardinality_and_arguments(scenario_data):
    """
    Property 4: Ordem, cardinalidade e argumentos das invocações do Pipeline

    Validates: Requirements 1.1, 2.1, 2.9, 6.5, 7.1, 7.8, 7.9, 12.4
    """
    route, kind, filename, content, extra, extra_form, extra_query, extra_headers = scenario_data

    call_log: list[tuple[str, tuple]] = []
    document_extractor_calls: list[tuple] = []

    router_module = analysis_module if route == ANALYSIS_ROUTE else vision_module

    safety_service = _make_safety_service(kind, extra, call_log)
    process_service = _make_process_service(route, extra["ocr_text"], call_log)

    app = FastAPI()
    app.include_router(analysis_router)
    app.include_router(vision_router)
    app.state.safety_service = safety_service
    if route == ANALYSIS_ROUTE:
        app.state.ocr_service = process_service
    else:
        app.state.vision_service = process_service

    def _extract_documents_wrapper(text):
        document_extractor_calls.append((text,))
        return {"cpf": [], "cnpj": [], "rg": []}

    with tempfile.TemporaryDirectory(prefix="p4-uploads-") as uploads_dir_str:
        uploads_dir = Path(uploads_dir_str)

        patches = [
            patch("app.utils.upload_handler.UPLOADS_DIR", uploads_dir),
            patch.object(analysis_module, "extract_documents", side_effect=_extract_documents_wrapper),
        ]
        if kind in SIZE_PATCHED_KINDS:
            patches.append(
                patch("app.utils.upload_handler.MAX_FILE_SIZE_BYTES", PATCHED_MAX_FILE_SIZE_BYTES)
            )
        for fn_name in SPIED_FUNCTIONS:
            original = getattr(router_module, fn_name)
            patches.append(patch.object(router_module, fn_name, _spy(fn_name, original, call_log)))

        headers = {f"x-{k}": v for k, v in extra_headers.items()}

        with _apply_all(patches):
            with TestClient(app) as client:
                response = client.post(
                    route,
                    files={"image": (filename, content, "image/jpeg")},
                    data=extra_form,
                    params=extra_query,
                    headers=headers,
                )

    body = response.json()
    names = [name for name, _ in call_log]

    # --- P4, parte 1: a sequência registrada é um prefixo de CANONICAL_ORDER ---
    #
    # `remove_temp_file()` é invocado **incondicionalmente** no `finally` de
    # cada handler (mesmo com `temp_path=None`, caso em que é um no-op), então
    # ele é sempre a última chamada observada, independente de onde o
    # Pipeline foi interrompido. A "sequência" testada quanto a ser um
    # prefixo é, portanto, a sequência SEM essa chamada de encerramento
    # incondicional; separadamente, verificamos que ela sempre está presente
    # e sempre por último — o que já é, em si, parte da ordem canônica (R7.1
    # etapa 7), apenas não contígua às etapas anteriores quando estas foram
    # interrompidas mais cedo.
    assert names, "nenhuma invocação registrada"
    assert names[-1] == "remove_temp_file", (
        f"remove_temp_file() deveria ser a última invocação registrada "
        f"(kind={kind!r}, rota={route!r}): {names!r}"
    )
    assert names.count("remove_temp_file") == 1, (
        f"remove_temp_file() invocado mais de uma vez: {names!r}"
    )

    pipeline_steps = names[:-1]
    canonical_prefix_steps = CANONICAL_ORDER[:-1]  # tudo exceto remove_temp_file
    assert len(pipeline_steps) <= len(canonical_prefix_steps), (
        f"sequência mais longa que a ordem canônica: {names!r}"
    )
    for i, name in enumerate(pipeline_steps):
        assert name == canonical_prefix_steps[i], (
            f"ordem violada na posição {i}: esperado {canonical_prefix_steps[i]!r}, "
            f"obtido {name!r}, sequência completa={names!r} (kind={kind!r}, rota={route!r})"
        )

    classify_count = names.count("classify")

    # --- P4, parte 2: cardinalidade de classify() ---
    assert classify_count <= 1, f"classify() invocado mais de uma vez: {names!r}"

    file_validations_passed = kind not in VALIDATION_FAILURE_KINDS
    if file_validations_passed and kind != "gate_unavailable":
        assert classify_count == 1, (
            f"classify() deveria ser invocado exatamente uma vez (kind={kind!r}, "
            f"rota={route!r}), obtido {classify_count!r}. sequência={names!r}"
        )
    else:
        assert classify_count == 0, (
            f"classify() não deveria ser invocado (kind={kind!r}, rota={route!r}). "
            f"sequência={names!r}"
        )

    # --- P4, parte 3: curto-circuito nas violações simultâneas de validação ---
    # `remove_temp_file` sempre fecha a sequência (no-op, sem arquivo criado).
    if kind in ("invalid_ext", "multi_ext_size", "multi_ext_magic"):
        assert pipeline_steps == ["validate_image_extension"], (
            f"validação deveria interromper na extensão (kind={kind!r}): {names!r}"
        )
        assert response.status_code == 400
        assert "sensivel" not in body
    elif kind in ("invalid_size", "multi_size_magic"):
        assert pipeline_steps == ["validate_image_extension", "read_and_validate_size"], (
            f"validação deveria interromper no tamanho (kind={kind!r}): {names!r}"
        )
        assert response.status_code == 400
        assert "sensivel" not in body
    elif kind == "bad_magic":
        assert pipeline_steps == [
            "validate_image_extension",
            "read_and_validate_size",
            "validate_magic_bytes",
        ], f"validação deveria interromper nos magic bytes: {names!r}"
        assert response.status_code == 400
        assert "sensivel" not in body

    # --- P4, parte 4: falhas do Gate — sem save_temp_file/process ---
    elif kind == "sensitive":
        assert response.status_code == 200
        assert body["sensivel"] is True
        assert "save_temp_file" not in names
        assert "process" not in names
    elif kind in ("gate_unavailable", "gate_exception", "gate_malformed"):
        assert response.status_code == 503
        assert body["sensivel"] is True
        assert "save_temp_file" not in names
        assert "process" not in names

    # --- P4, parte 5: caminho SFW completo — sequência canônica inteira ---
    elif kind == "sfw_success":
        assert response.status_code == 200
        assert body["sensivel"] is False
        assert names == CANONICAL_ORDER, (
            f"caminho SFW deveria produzir a sequência canônica completa: {names!r}"
        )

        # extract_documents(): exatamente uma vez em /extrairTextoImagem, com a
        # string idêntica à retornada por extract_text() (R6.5).
        if route == ANALYSIS_ROUTE:
            assert len(document_extractor_calls) == 1, (
                f"extract_documents() deveria ser invocado exatamente uma vez, "
                f"obtido {len(document_extractor_calls)!r}"
            )
            assert document_extractor_calls[0] == (extra["ocr_text"],), (
                f"extract_documents() recebeu string diferente da de extract_text(): "
                f"esperado {extra['ocr_text']!r}, obtido {document_extractor_calls[0]!r}"
            )
        else:
            assert len(document_extractor_calls) == 0

    else:  # pragma: no cover - defensivo, todo `kind` é tratado acima
        raise AssertionError(f"kind não tratado nas asserções: {kind!r}")
