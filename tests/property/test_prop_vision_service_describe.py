# Feature: image-analysis, Property 9, 12: describe() behavior

"""
Property 9:  `describe()` com arquivo indecodificável lança ValueError com o path
Property 12: Prompt interno contém todas as categorias de descrição

Validates: Requirements 2.5, 3.1, 3.2

P9  — Para qualquer caminho de arquivo inválido ou indecodificável passado a
      `describe()`, o VisionService SHALL lançar ValueError cuja mensagem
      contenha o path informado, permitindo ao chamador identificar qual
      arquivo causou o problema.

P12 — Para qualquer chamada a `describe()` (independentemente da imagem),
      o prompt enviado ao modelo SHALL conter referências a todos os elementos
      obrigatórios: objetos, pessoas, produtos, marcas, ações, danos e textos
      legíveis. O prompt SHALL ser em português brasileiro.
"""

import sys
import importlib
import types
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Stub out heavy optional dependencies before importing the service module.
# Same pattern used in test_prop_vision_service_load.py.
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
    mod.__path__ = []
    return mod


if "qwen_vl_utils" not in sys.modules:
    stub = _make_stub("qwen_vl_utils")
    stub.process_vision_info = MagicMock()  # type: ignore[attr-defined]
    sys.modules["qwen_vl_utils"] = stub


import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.vision_service import VisionService

# ---------------------------------------------------------------------------
# Patch targets (same as in test_prop_vision_service_load.py)
# ---------------------------------------------------------------------------

_PATCH_MODEL_CLS = (
    "app.services.vision_service.Qwen2_5_VLForConditionalGeneration"
)
_PATCH_PROCESSOR_CLS = (
    "app.services.vision_service.AutoProcessor"
)
_PATCH_PROCESS_VISION_INFO = (
    "app.services.vision_service.process_vision_info"
)
# describe() redimensiona a imagem antes de qualquer interação com o modelo, o
# que abriria o arquivo com PIL. Como estas propriedades quantificam sobre
# caminhos arbitrários — que não existem em disco —, o redimensionamento é
# substituído por no-op para que a exceção observada seja a do pipeline de
# inferência, e não um FileNotFoundError incidental.
_PATCH_RESIZE_IMAGE = (
    "app.services.vision_service._resize_image"
)


def _make_loaded_service() -> tuple["VisionService", MagicMock, MagicMock]:
    """
    Return a VisionService with _model and _processor already set to MagicMocks,
    bypassing load_model() entirely so tests stay fast and deterministic.
    """
    service = VisionService()
    mock_model = MagicMock()
    mock_processor = MagicMock()
    service._model = mock_model
    service._processor = mock_processor
    return service, mock_model, mock_processor


# ---------------------------------------------------------------------------
# Property 9 — describe() wraps non-RuntimeError exceptions as ValueError
#              containing the image_path in the message
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(image_path=st.text(min_size=1))
def test_p9_describe_undecipherable_raises_value_error_with_path(
    image_path: str,
) -> None:
    """
    Validates: Requirements 2.5

    For any image_path, when the internal inference pipeline raises a
    non-RuntimeError exception (simulating a file that cannot be decoded),
    VisionService.describe() must raise ValueError whose message contains
    the image_path string.
    """
    service, mock_model, mock_processor = _make_loaded_service()

    # Make the processor raise a generic Exception (non-RuntimeError) to
    # simulate a decode failure — this is the first point in describe() that
    # touches the path-dependent content.
    mock_processor.apply_chat_template.side_effect = Exception("decode error")

    with patch(_PATCH_RESIZE_IMAGE), patch(_PATCH_PROCESS_VISION_INFO) as mock_pvi:
        with pytest.raises(ValueError) as exc_info:
            service.describe(image_path)

    raised_message = str(exc_info.value)
    # The implementation uses {image_path!r} in the message, so control
    # characters and special chars are repr-escaped. We verify that either the
    # raw path OR its repr appears in the message — both satisfy the spec
    # requirement that the path be identifiable in the error message.
    assert (image_path in raised_message) or (repr(image_path) in raised_message), (
        f"Expected ValueError message to contain the path {image_path!r} "
        f"(or its repr), got: {raised_message!r}"
    )


@settings(max_examples=100)
@given(image_path=st.text(min_size=1))
def test_p9_describe_runtime_error_is_propagated_not_wrapped(
    image_path: str,
) -> None:
    """
    Validates: Requirements 2.5

    RuntimeError raised internally must be re-raised as-is (not wrapped),
    distinguishing infrastructure failures from decode failures.
    """
    service, mock_model, mock_processor = _make_loaded_service()

    # Simulate a RuntimeError from the model (e.g. CUDA out of memory)
    mock_processor.apply_chat_template.side_effect = RuntimeError("oom")

    with patch(_PATCH_RESIZE_IMAGE), patch(_PATCH_PROCESS_VISION_INFO):
        with pytest.raises(RuntimeError) as exc_info:
            service.describe(image_path)

    # Must NOT be re-wrapped; the original RuntimeError propagates directly
    assert str(exc_info.value) == "oom", (
        f"RuntimeError must propagate unchanged, got: {str(exc_info.value)!r}"
    )


# ---------------------------------------------------------------------------
# Property 12 — _PROMPT contains all 7 required description categories
#               and is in Portuguese
# ---------------------------------------------------------------------------

_REQUIRED_CATEGORIES = [
    "objetos",
    "pessoas",
    "produtos",
    "marcas",
    "ações",
    "danos",
    "textos",
]


@settings(max_examples=100)
@given(image_path=st.text(min_size=1))
def test_p12_prompt_contains_all_required_categories(
    image_path: str,
) -> None:
    """
    Validates: Requirements 3.1, 3.2

    VisionService._PROMPT must reference all 7 mandatory description
    categories regardless of which image is being described.
    """
    prompt = VisionService._PROMPT

    for category in _REQUIRED_CATEGORIES:
        assert category in prompt, (
            f"Expected _PROMPT to contain category {category!r}, "
            f"but it was not found. Prompt: {prompt!r}"
        )


@settings(max_examples=100)
@given(dummy=st.just(None))
def test_p12_prompt_is_in_portuguese(dummy: None) -> None:
    """
    Validates: Requirements 3.2

    VisionService._PROMPT must be in Portuguese (must contain the word
    'português' to confirm the language instruction is present).
    """
    prompt = VisionService._PROMPT

    assert "português" in prompt, (
        f"Expected _PROMPT to contain 'português' (language directive), "
        f"but it was not found. Prompt: {prompt!r}"
    )
