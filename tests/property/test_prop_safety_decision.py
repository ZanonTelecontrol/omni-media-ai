# Feature: image-moderation, Property 14: A regra de decisão do SafetyService é total e coerente

"""
Property 14: A regra de decisão do SafetyService é total e coerente

Para qualquer triplo de Scores em `[0.0, 1.0]` atribuídos a SFW, NSFW e NSFL e
qualquer Threshold em `[0.0, 1.0]`, `decide_category()` retorna um par cuja
categoria pertence a `{"sfw", "nsfw", "nsfl"}` e cujo Score é um `float` em
`[0.0, 1.0]` igual ao Score da categoria retornada, obedecendo a:

- se o maior entre os Scores de NSFW e NSFL é maior ou igual ao Threshold, a
  categoria retornada é a sensível de maior Score, com `"nsfl"` no caso de
  empate;
- se ambos são estritamente menores que o Threshold, a categoria retornada é
  `"sfw"` com o Score de SFW.

Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.15

A referência abaixo é escrita a partir do texto dos critérios de aceite
(`max` sobre os dois Scores sensíveis), e não a partir da expressão usada na
implementação, para que a comparação não replique o código sob teste.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.safety_service import (
    CATEGORY_NSFL,
    CATEGORY_NSFW,
    CATEGORY_SFW,
    VALID_CATEGORIES,
    decide_category,
)

# --- estratégias do design (Testing Strategy) ---------------------------------

score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
score_triples = st.one_of(
    st.tuples(score, score, score),
    score.map(lambda s: (1.0 - s, s, s)),  # nsfw == nsfl → empate
)
threshold_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)


def as_scores(triple: tuple[float, float, float]) -> dict[str, float]:
    """Mapeia o triplo gerado (sfw, nsfw, nsfl) para o dicionário de entrada."""
    score_sfw, score_nsfw, score_nsfl = triple
    return {
        CATEGORY_SFW: score_sfw,
        CATEGORY_NSFW: score_nsfw,
        CATEGORY_NSFL: score_nsfl,
    }


# --- modelo de referência derivado dos critérios de aceite --------------------


def reference_decide(scores: dict[str, float], threshold: float) -> tuple[str, float]:
    """Referência trivial: R3.4 (maior sensível), R3.15 (empate → nsfl), R3.5 (sfw)."""
    score_nsfw = scores[CATEGORY_NSFW]
    score_nsfl = scores[CATEGORY_NSFL]
    if max(score_nsfw, score_nsfl) >= threshold:
        if score_nsfl >= score_nsfw:
            return CATEGORY_NSFL, score_nsfl
        return CATEGORY_NSFW, score_nsfw
    return CATEGORY_SFW, scores[CATEGORY_SFW]


@given(triple=score_triples, threshold=threshold_strategy)
@settings(max_examples=100)
def test_decision_is_total_and_returns_valid_pair(
    triple: tuple[float, float, float], threshold: float
):
    """
    Property 14: A regra de decisão do SafetyService é total e coerente

    Totalidade: qualquer triplo em [0.0, 1.0] e qualquer Threshold em [0.0, 1.0]
    produzem um par (categoria válida, Score `float` em [0.0, 1.0]) igual ao
    Score da categoria retornada.

    Validates: Requirements 3.1, 3.2, 3.3
    """
    scores = as_scores(triple)

    result = decide_category(scores, threshold)

    assert isinstance(result, tuple) and len(result) == 2, (
        f"Esperado par ordenado, obtido {result!r} para scores={scores!r}, "
        f"threshold={threshold!r}"
    )
    category, returned_score = result
    assert category in VALID_CATEGORIES, (
        f"Categoria fora de {set(VALID_CATEGORIES)}: {category!r} para "
        f"scores={scores!r}, threshold={threshold!r}"
    )
    assert type(returned_score) is float, (
        f"Score deveria ser float, obtido {type(returned_score).__name__} "
        f"({returned_score!r}) para scores={scores!r}, threshold={threshold!r}"
    )
    assert 0.0 <= returned_score <= 1.0, (
        f"Score fora de [0.0, 1.0]: {returned_score!r} para scores={scores!r}, "
        f"threshold={threshold!r}"
    )
    assert returned_score == scores[category], (
        f"Score {returned_score!r} não corresponde ao da categoria {category!r} "
        f"({scores[category]!r}) para scores={scores!r}, threshold={threshold!r}"
    )


@given(triple=score_triples, threshold=threshold_strategy)
@settings(max_examples=100)
def test_decision_matches_reference_model(
    triple: tuple[float, float, float], threshold: float
):
    """
    Property 14: A regra de decisão do SafetyService é total e coerente

    Coerência: a decisão é a sensível de maior Score quando o maior entre NSFW e
    NSFL alcança o Threshold, e "sfw" quando ambos ficam estritamente abaixo.

    Validates: Requirements 3.4, 3.5
    """
    scores = as_scores(triple)

    category, returned_score = decide_category(scores, threshold)
    expected_category, expected_score = reference_decide(scores, threshold)

    assert (category, returned_score) == (expected_category, expected_score), (
        f"Divergência do modelo de referência: esperado "
        f"{(expected_category, expected_score)!r}, obtido {(category, returned_score)!r} "
        f"para scores={scores!r}, threshold={threshold!r}"
    )


@given(sensitive=score, score_sfw=score, threshold=threshold_strategy)
@settings(max_examples=100)
def test_tie_between_sensitive_scores_resolves_to_nsfl(
    sensitive: float, score_sfw: float, threshold: float
):
    """
    Property 14: A regra de decisão do SafetyService é total e coerente

    Empate exato entre NSFW e NSFL com Score maior ou igual ao Threshold resolve
    em "nsfl", acompanhado do Score dessa categoria.

    Validates: Requirements 3.15
    """
    scores = {
        CATEGORY_SFW: score_sfw,
        CATEGORY_NSFW: sensitive,
        CATEGORY_NSFL: sensitive,
    }
    # Threshold gerado e o pior caso de igualdade exata com o Score sensível.
    for candidate in (min(threshold, sensitive), sensitive):
        category, returned_score = decide_category(scores, candidate)
        assert category == CATEGORY_NSFL, (
            f"Empate deveria resolver em {CATEGORY_NSFL!r}, obtido {category!r} "
            f"para scores={scores!r}, threshold={candidate!r}"
        )
        assert returned_score == sensitive, (
            f"Score do empate deveria ser {sensitive!r}, obtido {returned_score!r} "
            f"para scores={scores!r}, threshold={candidate!r}"
        )
