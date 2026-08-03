# Feature: audio-transcription-api, Property 4: Concatenação de segmentos é fiel e completa

"""
Property 4: Concatenação de segmentos é fiel e completa

Validates: Requirements 2.3

Para qualquer lista de objetos de segmento com atributo `text` (incluindo listas
vazias, listas de um elemento, listas com strings contendo espaços, quebras de linha
e caracteres especiais), `TranscriptionService.transcribe` deve retornar exatamente
a concatenação ordenada de todos os valores `text`, sem inserir ou remover caracteres.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.transcription_service import TranscriptionService


@given(st.lists(st.builds(SimpleNamespace, text=st.text())))
@settings(max_examples=100)
def test_segment_concatenation_is_faithful(segments):
    """
    Verifica que TranscriptionService.transcribe retorna exatamente a concatenação
    de todos os atributos `text` dos segmentos, na ordem original, sem modificações.
    """
    # Create service with a mock model
    service = TranscriptionService()
    service._model = MagicMock()
    service._model.transcribe.return_value = (segments, None)

    result = service.transcribe("fake_path.wav")

    expected = "".join(s.text for s in segments)
    assert result == expected, (
        f"Esperado: {expected!r}\n"
        f"Obtido:   {result!r}\n"
        f"Segmentos: {[s.text for s in segments]}"
    )
