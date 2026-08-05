# Feature: image-moderation, Property 7: Formato da resposta de Conteúdo Sensível

"""
Property 7: Formato da resposta de Conteúdo Sensível

Para qualquer triplo de Scores em `[0.0, 1.0]` atribuídos a SFW, NSFW e NSFL
(incluindo o ramo de empate `nsfw == nsfl`) e qualquer Threshold em
`[0.0, 1.0]` tais que o gate decida por uma categoria sensível (isto é,
`max(nsfw, nsfl) >= threshold`), a resposta de `POST /extrairTextoImagem` e de
`POST /descreverImagem` tem status 200 e corpo cujo conjunto de chaves é
exatamente `{success, sensivel, categoria, score}`, com `categoria` igual à
decidida por `decide_category()` — desempate em `"nsfl"` — e `score` da
categoria vencedora em `[threshold, 1.0]`; e o corpo não contém nenhuma das
chaves `texto`, `tipo`, `cpf`, `cnpj`, `rg` ou `descricao`.

Validates: Requirements 1.2, 1.3, 2.2, 2.3, 3.4, 3.15
"""

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.routes.analysis import router as analysis_router
from app.routes.vision import router as vision_router
from app.services.safety_service import (
    CATEGORY_NSFL,
    CATEGORY_NSFW,
    CATEGORY_SFW,
    decide_category,
)

# --- estratégias (adaptadas de tests/property/test_prop_safety_decision.py) --

score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
score_triples = st.one_of(
    st.tuples(score, score, score),
    score.map(lambda s: (1.0 - s, s, s)),  # nsfw == nsfl → empate frequente
)
threshold_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
route_strategy = st.sampled_from(["/extrairTextoImagem", "/descreverImagem"])


def as_scores(triple: tuple[float, float, float]) -> dict[str, float]:
    """Mapeia o triplo gerado (sfw, nsfw, nsfl) para o dicionário de entrada."""
    score_sfw, score_nsfw, score_nsfl = triple
    return {
        CATEGORY_SFW: score_sfw,
        CATEGORY_NSFW: score_nsfw,
        CATEGORY_NSFL: score_nsfl,
    }


# Bytes JPEG mínimos válidos (magic bytes JPEG + payload arbitrário curto).
VALID_JPEG_BYTES = b"\xFF\xD8\xFF" + b"\x00" * 16

EXPECTED_KEYS = {"success", "sensivel", "categoria", "score"}
FORBIDDEN_KEYS = {"texto", "tipo", "cpf", "cnpj", "rg", "descricao"}


def _make_app(route: str, category: str, category_score: float) -> FastAPI:
    """Monta uma app FastAPI isolada com apenas a rota sob teste."""
    app = FastAPI()

    safety_service_mock = MagicMock()
    safety_service_mock.is_available = True
    safety_service_mock.classify.return_value = (category, category_score)

    if route == "/extrairTextoImagem":
        app.include_router(analysis_router)
        app.state.safety_service = safety_service_mock
        # /extrairTextoImagem não deveria alcançar o OcrService no ramo sensível,
        # mas o mock permissivo evita AttributeError caso o código mude.
        ocr_service_mock = MagicMock()
        ocr_service_mock.extract_text.return_value = ""
        app.state.ocr_service = ocr_service_mock
    else:
        app.include_router(vision_router)
        app.state.safety_service = safety_service_mock
        # /descreverImagem não deveria alcançar o VisionService no ramo
        # sensível, mas o mock permissivo evita AttributeError.
        vision_service_mock = MagicMock()
        vision_service_mock.describe.return_value = "descricao qualquer"
        app.state.vision_service = vision_service_mock

    return app


def _post_image(app: FastAPI, route: str):
    save_target = (
        "app.routes.analysis.save_temp_file"
        if route == "/extrairTextoImagem"
        else "app.routes.vision.save_temp_file"
    )
    remove_target = (
        "app.routes.analysis.remove_temp_file"
        if route == "/extrairTextoImagem"
        else "app.routes.vision.remove_temp_file"
    )
    with patch(save_target) as mock_save, patch(remove_target):
        mock_save.return_value = MagicMock()

        with TestClient(app) as client:
            return client.post(
                route,
                files={"image": ("imagem.jpg", VALID_JPEG_BYTES, "image/jpeg")},
            )


@given(route=route_strategy, triple=score_triples, threshold=threshold_strategy)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_sensitive_response_format(
    route: str, triple: tuple[float, float, float], threshold: float
):
    """
    Property 7: Formato da resposta de Conteúdo Sensível

    Validates: Requirements 1.2, 1.3, 2.2, 2.3, 3.4, 3.15
    """
    scores = as_scores(triple)

    # Exercitar somente o ramo SENSITIVE do gate: max(nsfw, nsfl) >= threshold.
    if max(scores[CATEGORY_NSFW], scores[CATEGORY_NSFL]) < threshold:
        return

    category, category_score = decide_category(scores, threshold)

    app = _make_app(route, category, category_score)
    response = _post_image(app, route)

    assert response.status_code == 200
    body = response.json()

    assert set(body.keys()) == EXPECTED_KEYS, (
        f"Conjunto de chaves inesperado: {set(body.keys())!r}, "
        f"esperado {EXPECTED_KEYS!r}"
    )

    assert body["success"] is True
    assert body["sensivel"] is True

    assert body["categoria"] == category, (
        f"categoria divergente: esperado {category!r} (decide_category, "
        f"desempate em {CATEGORY_NSFL!r}), obtido {body['categoria']!r} para "
        f"scores={scores!r}, threshold={threshold!r}"
    )

    assert threshold <= body["score"] <= 1.0, (
        f"score {body['score']!r} fora de [{threshold!r}, 1.0] para "
        f"categoria={category!r}, scores={scores!r}"
    )
    assert body["score"] == category_score

    for forbidden_key in FORBIDDEN_KEYS:
        assert forbidden_key not in body, (
            f"chave proibida {forbidden_key!r} presente no corpo: {body!r}"
        )
