"""Testes unitários do orçamento de contexto do llama.cpp, sem carregar GGUF."""

import pytest

from app.services.text_service import (
    LocalContextError,
    calculate_token_budget,
    dynamic_max_tokens,
    repair_truncated_json_object,
)


@pytest.mark.parametrize(
    ("chars", "expected"),
    [(100, 128), (1000, 128), (1001, 256), (4000, 256), (4001, 512), (10000, 512), (10001, 1024)],
)
def test_dynamic_max_tokens_by_input_size(chars, expected):
    assert dynamic_max_tokens(chars) == expected


def test_configured_ceiling_limits_dynamic_value():
    budget = calculate_token_budget(10001, 300, 8192, 512, None, True)
    assert budget.effective_max_tokens == 512


def test_context_limits_output_tokens():
    budget = calculate_token_budget(10001, 7800, 8192, 1024, None, True)
    assert budget.available_output_tokens == 328
    assert budget.effective_max_tokens == 328


def test_insufficient_context_is_controlled_error():
    with pytest.raises(LocalContextError):
        calculate_token_budget(10001, 8160, 8192, 1024, None, True)


def test_manual_limit_has_priority_within_ceilings():
    assert calculate_token_budget(100, 300, 8192, 1024, 300, True).effective_max_tokens == 300
    assert calculate_token_budget(100, 300, 8192, 1024, 2000, True).effective_max_tokens == 1024
    assert calculate_token_budget(100, 7908, 8192, 1024, 500, True).effective_max_tokens == 220


def test_repair_truncated_json_keeps_only_complete_top_level_fields():
    raw = '{"emitente":"Loja","total":74.80,"descricao":"incompleta'
    repaired = repair_truncated_json_object(raw)

    assert repaired == '{"emitente":"Loja","total":74.80}'


def test_repair_truncated_json_without_complete_fields_returns_empty_object():
    assert repair_truncated_json_object('{"emitente":"incompleto') == "{}"


def test_repeat_penalty_request_override_is_applied(monkeypatch):
    from app.utils.config import get_text_local_repeat_penalty

    monkeypatch.setenv("TEXT_LOCAL_REPEAT_PENALTY", "1.15")
    assert get_text_local_repeat_penalty() == 1.15
    assert get_text_local_repeat_penalty(1.35) == 1.35
