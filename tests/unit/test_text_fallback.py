"""Testes da contingência Groq → modelo local."""

from unittest.mock import MagicMock

from app.services.text_service import TextService
from app.utils.config import get_text_local_max_tokens


def _service_with_both_backends() -> TextService:
    service = TextService()
    service._primary_backend = "groq"
    service._fallback_backend = "local"
    service._local_runtime = "llamacpp"
    service._groq_client = object()
    service._llama_model = object()
    service._local_context_size = 8192
    return service


def test_uses_groq_when_primary_is_available() -> None:
    service = _service_with_both_backends()
    service._interpret_groq = MagicMock(return_value='{"origem":"groq"}')
    service._interpret_llamacpp = MagicMock()

    assert service.interpret("texto", max_tokens=100) == '{"origem":"groq"}'
    service._interpret_groq.assert_called_once_with("texto", 100)
    service._interpret_llamacpp.assert_not_called()


def test_uses_local_when_groq_fails() -> None:
    service = _service_with_both_backends()
    service._interpret_groq = MagicMock(side_effect=RuntimeError("Groq indisponível"))
    service._interpret_llamacpp = MagicMock(return_value='{"origem":"local"}')

    assert service.interpret("texto", max_tokens=100) == '{"origem":"local"}'
    service._interpret_llamacpp.assert_called_once_with("texto", get_text_local_max_tokens(), 100, None)
