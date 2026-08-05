# Feature: image-moderation, Property 15: Ciclo de vida de `SafetyService` e `OcrService`

"""
Property 15: Ciclo de vida de `SafetyService` e `OcrService`

Para qualquer serviço em `{SafetyService, OcrService}` e qualquer sequência de
invocações de `load_model()` com sucessos e falhas:

- `is_available` é `False` antes da primeira invocação e após qualquer falha de
  carregamento, e `True` somente após uma invocação concluir sem exceção;
- para qualquer exceção levantada internamente durante o carregamento,
  `load_model()` levanta `RuntimeError` cuja mensagem contém a representação da
  causa raiz;
- para qualquer `N >= 2` de invocações consecutivas após um carregamento bem
  sucedido, o recurso subjacente é construído exatamente uma vez e
  `is_available` não muda de valor;
- para qualquer entrada, incluindo bytes vazios e caminhos inexistentes,
  invocar o método de processamento enquanto `is_available` é `False` levanta
  `RuntimeError` — nunca `ValueError` ou `OSError` — sem que a entrada seja
  decodificada, aberta ou validada.

**Validates: Requirements 3.7, 3.8, 3.9, 3.10, 5.5, 5.6, 5.8, 5.10**

Nenhum modelo real é carregado: os colaboradores de cada serviço são
substituídos no namespace do próprio módulo (`ort`/`hf_hub_download` para o
SafetyService, `pytesseract` para o OcrService), no mesmo padrão de
`test_prop_vision_service_load.py`.

O "recurso subjacente" de cada serviço é o que a idempotência precisa proteger:
a `ort.InferenceSession` no SafetyService e a verificação do binário do
Tesseract (`get_tesseract_version()`) no OcrService — este último não carrega
nada em memória, então a contagem de construção é a contagem de verificações.
"""

import contextlib
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.ocr_service import OcrService
from app.services.safety_service import SafetyService

# --- estratégias --------------------------------------------------------------

#: Exceções internas arbitrárias levantadas durante o carregamento.
load_failures = st.builds(
    lambda cls, message: cls(message),
    st.sampled_from([ValueError, RuntimeError, OSError, MemoryError, KeyError, Exception]),
    st.text(min_size=1, max_size=60),
)

#: Sequência arbitrária de resultados de `load_model()`: `None` é sucesso.
load_sequences = st.lists(st.one_of(st.none(), load_failures), min_size=1, max_size=6)

#: Bytes de imagem, incluindo o caso de 0 bytes (R3.14).
image_byte_inputs = st.one_of(
    st.just(b""),
    st.binary(min_size=0, max_size=64),
    st.binary(min_size=10, max_size=64).map(lambda b: b"\xFF\xD8\xFF" + b),
)

#: Caminhos de arquivo, incluindo string vazia e caminhos inexistentes (R5.7).
image_path_inputs = st.one_of(
    st.just(""),
    st.just("/caminho/que/nao/existe/imagem.png"),
    st.text(max_size=40),
)


def _sequencer(outcomes):
    """
    Side effect que consome `outcomes` em ordem: `None` devolve um recurso novo,
    uma exceção é levantada. Depois de esgotada a lista, devolve sucesso.
    """
    remaining = iter(outcomes)

    def side_effect(*args, **kwargs):
        outcome = next(remaining, None)
        if outcome is not None:
            raise outcome
        return MagicMock()

    return side_effect


# --- harnesses: um por serviço ------------------------------------------------


class SafetyHarness:
    """Adaptador do SafetyService para as asserções genéricas de ciclo de vida."""

    name = "SafetyService"
    inputs = image_byte_inputs

    @staticmethod
    def new() -> SafetyService:
        return SafetyService()

    @staticmethod
    @contextlib.contextmanager
    def patched(outcomes):
        """Substitui o runtime ONNX e o download do artefato; devolve o mock do recurso."""
        ort_stub = MagicMock()
        ort_stub.InferenceSession.side_effect = _sequencer(outcomes)
        with patch("app.services.safety_service.ort", ort_stub), patch(
            "app.services.safety_service.hf_hub_download",
            MagicMock(return_value="/tmp/modelo-inexistente.onnx"),
        ), patch(
            "app.services.safety_service.get_safety_model_variant",
            MagicMock(return_value="s"),
        ):
            yield ort_stub.InferenceSession

    @staticmethod
    @contextlib.contextmanager
    def guarded():
        """Substitui tudo que tocaria na entrada, para provar que nada é tocado."""
        image = MagicMock()
        with patch("app.services.safety_service.Image", image):
            yield {"Image.open": image.open}

    @staticmethod
    def process(service: SafetyService, value):
        return service.classify(value)


class OcrHarness:
    """Adaptador do OcrService para as asserções genéricas de ciclo de vida."""

    name = "OcrService"
    inputs = image_path_inputs

    @staticmethod
    def new() -> OcrService:
        return OcrService()

    @staticmethod
    @contextlib.contextmanager
    def patched(outcomes):
        """Substitui o motor de OCR; devolve o mock da verificação do binário."""
        pytesseract_stub = MagicMock()
        pytesseract_stub.get_tesseract_version.side_effect = _sequencer(outcomes)
        pytesseract_stub.get_languages.return_value = ["por", "eng"]
        with patch("app.services.ocr_service.pytesseract", pytesseract_stub), patch(
            "app.services.ocr_service.get_ocr_language", MagicMock(return_value="por")
        ):
            yield pytesseract_stub.get_tesseract_version

    @staticmethod
    @contextlib.contextmanager
    def guarded():
        """Substitui abertura, inspeção de caminho e motor de reconhecimento."""
        image = MagicMock()
        path_cls = MagicMock()
        pytesseract_stub = MagicMock()
        with patch("app.services.ocr_service.Image", image), patch(
            "app.services.ocr_service.Path", path_cls
        ), patch("app.services.ocr_service.pytesseract", pytesseract_stub):
            yield {
                "Image.open": image.open,
                "Path": path_cls,
                "pytesseract.image_to_string": pytesseract_stub.image_to_string,
            }

    @staticmethod
    def process(service: OcrService, value):
        return service.extract_text(value)


HARNESSES = (SafetyHarness, OcrHarness)
HARNESS_IDS = [harness.name for harness in HARNESSES]


# --- P15.a: is_available acompanha a sequência de carregamentos ----------------


@pytest.mark.parametrize("harness", HARNESSES, ids=HARNESS_IDS)
@given(outcomes=load_sequences)
@settings(max_examples=100)
def test_is_available_tracks_load_outcomes(harness, outcomes):
    """
    Property 15: Ciclo de vida de `SafetyService` e `OcrService`

    Sequência arbitrária de sucessos e falhas: `is_available` é `False` antes da
    primeira invocação e após qualquer falha, `True` somente depois de uma
    invocação sem exceção, e a falha vem como `RuntimeError` com a causa raiz na
    mensagem. O recurso subjacente é construído apenas enquanto o serviço não
    está disponível.

    **Validates: Requirements 3.7, 3.9, 3.10, 5.5, 5.8, 5.10**
    """
    with harness.patched(outcomes) as resource:
        service = harness.new()

        assert service.is_available is False, (
            f"{harness.name}.is_available deveria ser False antes da primeira "
            f"invocação de load_model(), obtido {service.is_available!r}"
        )

        loaded = False
        expected_constructions = 0

        for index, outcome in enumerate(outcomes):
            if loaded:
                # Já disponível: retorna sem recarregar e sem alterar o estado.
                service.load_model()
                assert service.is_available is True, (
                    f"{harness.name}.is_available mudou para False numa recarga "
                    f"idempotente (invocação {index + 1} de {outcomes!r})"
                )
                continue

            if outcome is None:
                service.load_model()
                loaded = True
                expected_constructions += 1
                assert service.is_available is True, (
                    f"{harness.name}.is_available deveria ser True após "
                    f"load_model() concluir sem exceção (invocação {index + 1} "
                    f"de {outcomes!r})"
                )
                continue

            with pytest.raises(RuntimeError) as exc_info:
                service.load_model()
            expected_constructions += 1

            raised = exc_info.value
            assert str(outcome) in str(raised), (
                f"A mensagem do RuntimeError de {harness.name}.load_model() "
                f"deveria conter a causa raiz {str(outcome)!r}, obtido "
                f"{str(raised)!r} (invocação {index + 1} de {outcomes!r})"
            )
            assert raised.__cause__ is outcome, (
                f"{harness.name}.load_model() deveria encadear a causa raiz em "
                f"__cause__, obtido {raised.__cause__!r} para {outcome!r}"
            )
            assert service.is_available is False, (
                f"{harness.name}.is_available deveria continuar False após uma "
                f"falha de carregamento (invocação {index + 1} de {outcomes!r})"
            )

        assert resource.call_count == expected_constructions, (
            f"O recurso subjacente de {harness.name} deveria ser construído "
            f"{expected_constructions} vez(es) para a sequência {outcomes!r}, "
            f"obtido {resource.call_count}"
        )


# --- P15.b: N >= 2 recargas constroem o recurso exatamente uma vez ------------


@pytest.mark.parametrize("harness", HARNESSES, ids=HARNESS_IDS)
@given(n_calls=st.integers(min_value=2, max_value=8))
@settings(max_examples=100)
def test_consecutive_reloads_construct_resource_once(harness, n_calls):
    """
    Property 15: Ciclo de vida de `SafetyService` e `OcrService`

    Para qualquer `N >= 2` invocações consecutivas de `load_model()` com sucesso,
    o recurso subjacente é construído exatamente uma vez e `is_available`
    permanece `True` em cada ponto.

    **Validates: Requirements 3.9, 3.10, 5.8, 5.10**
    """
    with harness.patched([]) as resource:
        service = harness.new()

        for index in range(n_calls):
            service.load_model()
            assert service.is_available is True, (
                f"{harness.name}.is_available deveria ser True após a invocação "
                f"{index + 1} de {n_calls} de load_model()"
            )

        assert resource.call_count == 1, (
            f"O recurso subjacente de {harness.name} deveria ser construído "
            f"exatamente uma vez para {n_calls} invocações de load_model(), "
            f"obtido {resource.call_count}"
        )


# --- P15.c: processamento indisponível levanta RuntimeError sem tocar na entrada


@pytest.mark.parametrize("harness", HARNESSES, ids=HARNESS_IDS)
@given(
    value=st.data(),
    failed_load=st.booleans(),
    failure=load_failures,
)
@settings(max_examples=100)
def test_processing_while_unavailable_raises_runtime_error(
    harness, value, failed_load, failure
):
    """
    Property 15: Ciclo de vida de `SafetyService` e `OcrService`

    Com `is_available` falso — tanto por `load_model()` nunca ter sido invocado
    quanto por ter falhado — o método de processamento levanta `RuntimeError`,
    nunca `ValueError` nem `OSError`, sem decodificar, abrir ou validar a
    entrada recebida.

    **Validates: Requirements 3.8, 5.6**
    """
    entrada = value.draw(harness.inputs)

    with harness.patched([failure]):
        service = harness.new()
        if failed_load:
            with pytest.raises(RuntimeError):
                service.load_model()

    assert service.is_available is False, (
        f"{harness.name}.is_available deveria ser False antes do processamento "
        f"(failed_load={failed_load!r})"
    )

    with harness.guarded() as untouched:
        with pytest.raises(BaseException) as exc_info:
            harness.process(service, entrada)

        raised = exc_info.value
        assert isinstance(raised, RuntimeError), (
            f"{harness.name} deveria levantar RuntimeError com is_available "
            f"falso, obtido {type(raised).__name__}: {raised!r} para entrada "
            f"{entrada!r}"
        )
        assert not isinstance(raised, (ValueError, OSError)), (
            f"{harness.name} não deve levantar ValueError nem OSError com "
            f"is_available falso, obtido {type(raised).__name__} para entrada "
            f"{entrada!r}"
        )

        for label, collaborator in untouched.items():
            assert collaborator.call_count == 0, (
                f"{harness.name} tocou em {label} antes da guarda de "
                f"disponibilidade ({collaborator.call_count} invocação(ões)) "
                f"para entrada {entrada!r}"
            )
